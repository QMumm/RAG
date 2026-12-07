"""Simulate RRF settings from fixed candidate rankings without calling model services."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_METRICS = ("precision", "recall", "ndcg", "hit_rate", "mrr")
_REFERENCE = "rrf_k60_bm25_1_vector_1"


def _fused_ids(bm25_ids: list[str], vector_ids: list[str], k: int, weights: tuple[int, int]):
    from rag_learning.models import Chunk
    from rag_learning.retrieval import reciprocal_rank_fusion

    if weights == (1, 1):
        # Equal-weight experiments use the production implementation and tie-breaking.
        chunks = {
            chunk_id: Chunk(chunk_id, "experiment", "", "")
            for chunk_id in set(bm25_ids) | set(vector_ids)
        }
        return [chunk.chunk_id for chunk in reciprocal_rank_fusion(
            [(chunks[chunk_id], 0.0) for chunk_id in bm25_ids],
            [(chunk_id, 0.0) for chunk_id in vector_ids], chunks, rrf_k=k,
        )]
    scores: dict[str, float] = {}
    for ids, weight in zip((bm25_ids, vector_ids), weights, strict=True):
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


def compare_retrieval_strategies(report: dict) -> dict:
    """Hold candidate pools fixed; compare smoothing and weights to equal RRF at k=60."""
    from rag_learning.evaluation import ranking_metrics
    from rag_learning.evaluation_comparison import compare_evaluation_reports

    compare_evaluation_reports(report, report, methods=["bm25", "vector"])
    source_rows = sorted(report["results"], key=lambda row: row["query_id"])
    variants = []
    for rrf_k in (0, 10, 30, 60):
        for weights in ((1, 1), (2, 1), (1, 2)):
            rows = []
            for source in source_rows:
                if not source["answerable"]:
                    rows.append({
                        "query_id": source["query_id"], "answerable": False, "metrics": None,
                    })
                    continue
                ranking = _fused_ids(
                    source["rankings"]["bm25"], source["rankings"]["vector"], rrf_k, weights,
                )
                rows.append({
                    "query_id": source["query_id"], "answerable": True,
                    "relevant_ids": list(source["relevant_ids"]), "ranking": ranking,
                    "metrics": ranking_metrics(ranking, set(source["relevant_ids"]),
                                               report["config"]["k"]),
                })
            answerable = [row for row in rows if row["answerable"]]
            variants.append({
                "id": f"rrf_k{rrf_k}_bm25_{weights[0]}_vector_{weights[1]}",
                "rrf_k": rrf_k, "bm25_weight": weights[0], "vector_weight": weights[1],
                "metrics": {
                    metric: sum(row["metrics"][metric] for row in answerable) / len(answerable)
                    for metric in _METRICS
                },
                "results": rows,
            })
    reference = next(variant for variant in variants if variant["id"] == _REFERENCE)
    reference_rows = {row["query_id"]: row for row in reference["results"]}
    for variant in variants:
        variant["deltas"] = {
            metric: variant["metrics"][metric] - reference["metrics"][metric]
            for metric in _METRICS
        }
        variant["regressed_query_ids"] = [
            row["query_id"] for row in variant["results"]
            if row["answerable"] and any(
                row["metrics"][metric]
                < reference_rows[row["query_id"]]["metrics"][metric] - 1e-12
                for metric in _METRICS
            )
        ]
    return {
        "schema_version": 1,
        "dataset": deepcopy(report["dataset"]),
        "source_config": deepcopy(report["config"]),
        "reference": {
            key: deepcopy(reference[key]) for key in (
                "id", "rrf_k", "bm25_weight", "vector_weight", "metrics",
            )
        },
        "simulation": "Fixed BM25 and vector candidates; no embedding, reranking or generation",
        "variants": variants,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True,
                        help="Existing evaluation JSON with scored BM25 and vector rankings")
    parser.add_argument("--output", type=Path, help="Write the complete experiment JSON")
    args = parser.parse_args(argv)
    try:
        if args.output and (
            args.output.resolve() == args.report.resolve()
            or (args.output.exists() and args.report.exists()
                and args.output.samefile(args.report))
        ):
            parser.error("Experiment output must not overwrite the source evaluation report")
        try:
            report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        except (UnicodeError, ValueError) as exc:
            raise ValueError("Input must contain a valid UTF-8 evaluation JSON report") from exc
        experiment = compare_retrieval_strategies(report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(experiment, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Dataset: {experiment['dataset']['id']} | {experiment['dataset']['fingerprint']}")
    print("Reference: equal-weight RRF k=60, recomputed from the input candidate rankings")
    print("Variant                         Precision  Recall   nDCG     Hit      MRR   Regressed")
    for variant in experiment["variants"]:
        metrics = variant["metrics"]
        print(
            f"{variant['id']:32} " + "  ".join(f"{metrics[key]:.5f}" for key in _METRICS)
            + f"  {len(variant['regressed_query_ids'])}"
        )
    print("Experiments reuse fixed candidates; they do not select or apply a production strategy.")
    if args.output:
        print(f"Experiment: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
