"""Fixed candidate experiments are reproducible and never invoke model providers."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
from test_evaluation_comparison import report

from rag_learning import providers
from rag_learning.evaluation import ranking_metrics
from rag_learning.models import Chunk
from rag_learning.retrieval import reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/compare_retrieval_strategies.py"))


def hybrid_report():
    source = report(methods=("bm25", "vector", "rrf"))
    # The vector model disagrees with lexical retrieval on q1; the report itself
    # remains a valid evaluation with genuine per-method rankings and averages.
    for row in source["results"]:
        if not row["answerable"]:
            continue
        if row["query_id"] == "q1":
            row["relevant_ids"] = ["q1-a-target"]
            row["rankings"] = {
                method: ["q1-a-target", "q1-z-noise"] for method in row["rankings"]
            }
            row["rankings"]["vector"].reverse()
        ids = set(row["rankings"]["bm25"]) | set(row["rankings"]["vector"])
        chunks = {chunk_id: Chunk(chunk_id, "doc", "file", "") for chunk_id in ids}
        fused = reciprocal_rank_fusion(
            [(chunks[chunk_id], 0.0) for chunk_id in row["rankings"]["bm25"]],
            [(chunk_id, 0.0) for chunk_id in row["rankings"]["vector"]], chunks, rrf_k=60,
        )
        row["rankings"]["rrf"] = [chunk.chunk_id for chunk in fused]
        for method, ranking in row["rankings"].items():
            row["metrics"][method] = ranking_metrics(
                ranking, set(row["relevant_ids"]), source["config"]["k"],
            )
    rows = [row for row in source["results"] if row["answerable"]]
    for method in source["metrics"]:
        source["metrics"][method] = {
            metric: sum(row["metrics"][method][metric] for row in rows) / len(rows)
            for metric in source["metrics"][method]
        }
    return source


def test_reference_matches_production_fusion_and_experiments_do_not_mutate_input():
    source = hybrid_report()
    before = deepcopy(source)
    experiment = SCRIPT["compare_retrieval_strategies"](source)
    assert source == before
    assert len(experiment["variants"]) == 12
    assert experiment == SCRIPT["compare_retrieval_strategies"](source)
    reference = next(
        row for row in experiment["variants"] if row["id"] == "rrf_k60_bm25_1_vector_1"
    )
    assert reference["metrics"] == source["metrics"]["rrf"]
    assert all(delta == 0 for delta in reference["deltas"].values())
    for row in reference["results"]:
        source_row = next(item for item in source["results"] if item["query_id"] == row["query_id"])
        if row["answerable"]:
            assert row["ranking"] == source_row["rankings"]["rrf"]
        else:
            assert row["metrics"] is None


def test_weighted_experiments_show_query_regressions_and_fixed_rankings():
    experiment = SCRIPT["compare_retrieval_strategies"](hybrid_report())
    variants = {row["id"]: row for row in experiment["variants"]}
    lexical = variants["rrf_k60_bm25_2_vector_1"]
    semantic = variants["rrf_k60_bm25_1_vector_2"]
    assert lexical["regressed_query_ids"] == []
    assert semantic["regressed_query_ids"] == ["q1"]
    assert semantic["metrics"]["mrr"] < lexical["metrics"]["mrr"]
    assert semantic["deltas"]["mrr"] < 0
    assert lexical["results"][1]["ranking"][0] == "q1-a-target"
    assert semantic["results"][1]["ranking"][0] == "q1-z-noise"


def test_cli_reuses_report_without_providers_and_writes_deterministic_output(
    tmp_path, monkeypatch, capsys,
):
    for name in ("create_embedder", "create_generator", "create_reranker", "create_providers"):
        monkeypatch.setattr(providers, name, lambda *args: pytest.fail("Model was initialized"))
    source = tmp_path / "source.json"
    source.write_text(json.dumps(hybrid_report()), encoding="utf-8")
    before = source.read_bytes()
    output = tmp_path / "nested/experiment.json"
    arguments = ["--report", str(source), "--output", str(output)]
    assert SCRIPT["main"](arguments) == 0
    first = output.read_bytes()
    assert SCRIPT["main"](arguments) == 0
    assert output.read_bytes() == first
    assert source.read_bytes() == before
    assert json.loads(first)["reference"]["rrf_k"] == 60
    assert "recomputed from the input candidate rankings" in capsys.readouterr().out


def test_invalid_or_lexical_only_reports_are_rejected_without_overwriting_output(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "experiment.json"
    output.write_text("previous experiment", encoding="utf-8")
    for value in ([], report(), {**hybrid_report(), "schema_version": 99}):
        source.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(SystemExit) as error:
            SCRIPT["main"](["--report", str(source), "--output", str(output)])
        assert error.value.code == 2
        assert output.read_text(encoding="utf-8") == "previous experiment"


def test_source_report_is_protected_even_when_output_path_resolves_to_it(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(hybrid_report()), encoding="utf-8")
    before = source.read_bytes()
    with pytest.raises(SystemExit) as error:
        SCRIPT["main"]([
            "--report", str(source), "--output", str(source.parent / "." / source.name),
        ])
    assert error.value.code == 2
    assert source.read_bytes() == before
