"""Evaluate retrieval methods and optionally check a reviewed baseline; BM25 runs offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _same_file(left: Path, right: Path) -> bool:
    return left.resolve() == right.resolve() or (
        left.exists() and right.exists() and left.samefile(right)
    )


def _print_comparison(comparison: dict) -> None:
    print(f"Baseline check: {'PASSED' if comparison['passed'] else 'FAILED'}")
    print(f"Allowed absolute metric drop: {comparison['max_drop']:.6g}")
    print("Method / metric          Baseline  Current   Delta")
    for method, metrics in comparison["metrics"].items():
        for metric, values in metrics.items():
            status = "PASS" if values["passed"] else "FAIL"
            print(
                f"{method + '/' + metric:24} {values['baseline']:.6f}  "
                f"{values['current']:.6f}  {values['delta']:+.6g}  {status}"
            )
    regressions = comparison["query_regressions"]
    if regressions:
        print("Per-query metric drops (diagnostic; the gate uses aggregate metrics):")
        for row in regressions[:10]:
            print(f"  {row['query_id']} {row['method']}/{row['metric']}: {row['delta']:+.6g}")
        if len(regressions) > 10:
            print(f"  ... {len(regressions) - 10} more in the comparison report")


def main(argv: list[str] | None = None) -> int:
    from rag_learning.config import Settings
    from rag_learning.evaluation import EvaluationOptions, evaluate_dataset, load_dataset
    from rag_learning.evaluation_comparison import compare_evaluation_reports
    from rag_learning.model_settings import (
        ModelSettingsSaveError,
        load_model_settings,
        settings_path,
    )
    from rag_learning.providers import ProviderError, create_embedder, create_reranker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/evaluation/v1/manifest.json",
        help="Versioned manifest (default: bundled rag-teaching-v1)",
    )
    parser.add_argument(
        "--lexical-only", action="store_true", help="Run BM25 without model services",
    )
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    parser.add_argument(
        "--chunk-strategy", choices=["paragraph", "fixed", "markdown_heading"], default="paragraph",
    )
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output", type=Path, help="Write a reproducible JSON report")
    parser.add_argument("--baseline", type=Path, help="Fail if metrics regress against this report")
    parser.add_argument(
        "--max-drop", type=float,
        help="Allowed absolute drop per aggregate metric, from 0 to 1 (default: 0)",
    )
    parser.add_argument(
        "--compare-method", action="append", choices=["bm25", "vector", "rrf", "rerank"],
        help="Compare only this baseline method; repeat to select more (default: all)",
    )
    parser.add_argument(
        "--comparison-output", type=Path, help="Write baseline deltas and per-query regressions",
    )
    args = parser.parse_args(argv)
    if not args.baseline and any(
        value is not None for value in (args.max_drop, args.compare_method, args.comparison_output)
    ):
        parser.error("Comparison options require --baseline")
    max_drop = args.max_drop if args.max_drop is not None else 0.0
    if not math.isfinite(max_drop) or not 0 <= max_drop <= 1:
        parser.error("--max-drop must be a finite number between 0 and 1")
    baseline = comparison = None
    try:
        if args.baseline:
            for output in (args.output, args.comparison_output):
                if output and _same_file(output, args.baseline):
                    parser.error("Output files must not overwrite the baseline")
            if args.output and args.comparison_output and _same_file(
                args.output, args.comparison_output,
            ):
                parser.error("Evaluation and comparison outputs must be different files")
            try:
                baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
            except (UnicodeError, ValueError) as exc:
                raise ValueError("Baseline must contain a valid UTF-8 JSON report") from exc
            # Reject corrupt baselines and invalid comparison options before any provider call.
            compare_evaluation_reports(
                baseline, baseline, max_drop=max_drop, methods=args.compare_method,
            )
        options = EvaluationOptions(
            args.chunk_size, args.chunk_overlap, args.chunk_strategy, args.candidates,
            args.k, args.rrf_k,
        )
        options.validate()
        dataset = load_dataset(args.dataset)
        dataset_directory = args.dataset.resolve().parent
        input_paths = [args.dataset, *(
            dataset_directory / document.source for document in dataset.documents
        )]
        for output in (args.output, args.comparison_output):
            if output and any(_same_file(output, source) for source in input_paths):
                parser.error("Output files must not overwrite the dataset manifest or documents")
        embedder = reranker = None
        if not args.lexical_only:
            # Evaluation uses no answer generator. Its configuration must not require
            # unrelated credentials or initialize a generation model.
            settings = load_model_settings(replace(
                Settings.from_env(providers_only=True),
                data_dir=Path(os.getenv("DATA_DIR", "./data")).expanduser(),
                generation_provider="ollama",
            ))
            for output in (args.output, args.comparison_output):
                if output and _same_file(output, settings_path(settings)):
                    parser.error("Output files must not overwrite saved model settings")
            settings.validate_providers()
            embedder = create_embedder(settings)
            if settings.rerank_provider != "none":
                reranker = create_reranker(settings)
        report = evaluate_dataset(dataset, options, embedder=embedder, reranker=reranker)
        if not args.lexical_only:
            report["config"]["rerank_provider"] = settings.rerank_provider
            report["config"]["rerank_model"] = (
                settings.rerank_model if settings.rerank_provider != "none" else None
            )
        if args.output:
            _write_report(args.output, report)
        if baseline is not None:
            comparison = compare_evaluation_reports(
                baseline, report, max_drop=max_drop, methods=args.compare_method,
            )
            if args.comparison_output:
                _write_report(args.comparison_output, comparison)
    except ProviderError:
        print(
            "Evaluation provider failed. Check model availability and credentials.",
            file=sys.stderr,
        )
        return 1
    except ModelSettingsSaveError:
        parser.error("Saved model settings could not be loaded")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    metadata = report["dataset"]
    print(f"Dataset: {metadata['id']} v{metadata['version']} | SHA-256: {metadata['fingerprint']}")
    print(
        f"Queries: {metadata['queries']} | Answerable: {metadata['answerable']} | "
        f"No-answer: {metadata['unanswerable']} | Chunks: {metadata['chunks']}"
    )
    print(
        f"Chunking: {options.chunk_strategy} {options.chunk_size}/{options.chunk_overlap} | "
        f"Candidates: {options.candidates} | RRF constant: {options.rrf_k}"
    )
    print("Metrics average answerable queries only; no-answer rows do not measure refusal quality.")
    print(
        f"Method             P@{options.k}    R@{options.k}   "
        f"nDCG@{options.k}  Hit@{options.k}    MRR"
    )
    for name, values in report["metrics"].items():
        if values is None:
            print(f"{name:18} no answerable queries")
        else:
            print(
                f"{name:18} {values['precision']:.3f}  {values['recall']:.3f}  "
                f"{values['ndcg']:.3f}  {values['hit_rate']:.3f}  {values['mrr']:.3f}"
            )
    for name, reason in report["skipped"].items():
        print(f"{name}: skipped ({reason})")
    if dataset.synthetic:
        print("This synthetic teaching dataset is not a production benchmark.")
    if args.output:
        print(f"Report: {args.output}")
    if comparison is not None:
        _print_comparison(comparison)
        if args.comparison_output:
            print(f"Comparison: {args.comparison_output}")
        if not comparison["passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
