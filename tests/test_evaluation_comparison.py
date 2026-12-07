"""Regression gates require compatible, internally consistent retrieval evidence."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from rag_learning.evaluation import ranking_metrics
from rag_learning.evaluation_comparison import compare_evaluation_reports

BASELINE = Path(__file__).resolve().parents[1] / "docs/evaluation-baseline.json"
METHODS = ("bm25", "vector", "rrf", "rerank")
METRICS = ("precision", "recall", "ndcg", "hit_rate", "mrr")


def report(*, methods=("bm25",), lowered=()):
    results = []
    for query_id in ("q2", "q1"):
        target, noise = f"{query_id}-target", f"{query_id}-noise"
        ranking = [noise, target] if query_id in lowered else [target, noise]
        results.append({
            "query_id": query_id, "answerable": True, "relevant_ids": [target],
            "rankings": {method: list(ranking) for method in methods},
            "metrics": {method: ranking_metrics(ranking, {target}, 2) for method in methods},
        })
    results.append({"query_id": "no-answer", "answerable": False, "metrics": None})
    return {
        "schema_version": 1,
        "dataset": {
            "id": "comparison-tests", "version": 1, "fingerprint": "a" * 64,
            "synthetic": True, "documents": 2, "queries": 3, "answerable": 2,
            "unanswerable": 1, "chunks": 4,
        },
        "config": {
            "chunk_size": 250, "chunk_overlap": 40, "chunk_strategy": "paragraph",
            "candidates": 20, "k": 2, "rrf_k": 60,
            "embedding_provider": "FakeEmbeddings" if len(methods) > 1 else None,
            "embedding_model": "embedding-model" if len(methods) > 1 else None,
            "reranker": "FakeReranker" if "rerank" in methods else None,
            **({"rerank_provider": "fake", "rerank_model": "rerank-model"}
               if "rerank" in methods else {}),
        },
        "skipped": {method: "not_enabled" for method in METHODS if method not in methods},
        "metrics": {
            method: {
                metric: sum(row["metrics"][method][metric] for row in results[:2]) / 2
                for metric in METRICS
            } for method in methods
        },
        "results": results,
    }


def test_checked_in_baseline_compares_with_itself_without_mutation():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    before = deepcopy(baseline)
    comparison = compare_evaluation_reports(baseline, baseline)
    assert comparison["schema_version"] == 1
    assert comparison["passed"] is True
    assert comparison["methods"] == ["bm25"]
    assert comparison["max_drop"] == 0.0
    assert comparison["regressions"] == comparison["query_regressions"] == []
    assert comparison["dataset"] == {
        key: baseline["dataset"][key] for key in ("id", "version", "fingerprint")
    }
    assert all(value["delta"] == 0 for value in comparison["metrics"]["bm25"].values())
    assert baseline == before


def test_decrease_fails_and_lists_aggregate_and_query_diagnostics():
    baseline, current = report(), report(lowered=("q1",))
    comparison = compare_evaluation_reports(baseline, current)
    assert comparison["passed"] is False
    assert [row["metric"] for row in comparison["regressions"]] == ["ndcg", "mrr"]
    assert comparison["metrics"]["bm25"]["mrr"] == {
        "baseline": 1.0, "current": 0.75, "delta": -0.25, "passed": False,
    }
    assert all(row["query_id"] == "q1" for row in comparison["query_regressions"])
    assert comparison["query_regressions"][-1] == {
        "query_id": "q1", "method": "bm25", "metric": "mrr", "baseline": 1.0,
        "current": 0.5, "delta": -0.5,
    }
    assert compare_evaluation_reports(current, baseline)["passed"] is True


def test_threshold_is_absolute_inclusive_and_keeps_query_diagnostics():
    baseline, current = report(), report(lowered=("q1",))
    accepted = compare_evaluation_reports(baseline, current, max_drop=0.25)
    assert accepted["passed"] is True
    assert accepted["regressions"] == []
    assert len(accepted["query_regressions"]) == 2
    assert compare_evaluation_reports(baseline, current, max_drop=0.25 - 5e-13)["passed"]
    assert not compare_evaluation_reports(baseline, current, max_drop=0.25 - 2e-12)["passed"]


def test_only_aggregate_regressions_decide_the_gate_and_order_is_stable():
    baseline = report(methods=METHODS, lowered=("q1",))
    current = report(methods=METHODS, lowered=("q2",))
    first = compare_evaluation_reports(baseline, current, methods=["rerank", "bm25"])
    current["results"].reverse()
    assert compare_evaluation_reports(baseline, current, methods=["bm25", "rerank"]) == first
    assert first["passed"] is True
    assert first["regressions"] == []
    assert first["methods"] == ["bm25", "rerank"]
    assert [row["method"] for row in first["query_regressions"]] == [
        "bm25", "bm25", "rerank", "rerank",
    ]


def test_bm25_compares_lexical_and_full_reports_and_ignores_unrelated_identity():
    baseline, current = report(), report(methods=METHODS)
    current["config"]["rrf_k"] = 30
    current["dataset"]["chunks"] = 5
    assert compare_evaluation_reports(baseline, current)["passed"]
    assert compare_evaluation_reports(current, baseline, methods=["bm25"])["passed"]
    with pytest.raises(ValueError, match="must be scored"):
        compare_evaluation_reports(current, baseline)


@pytest.mark.parametrize("methods", [[], ["unknown"], ["bm25", "bm25"], "bm25", [None], 1])
def test_explicit_methods_must_be_a_nonempty_unique_known_sequence(methods):
    with pytest.raises(ValueError, match="methods"):
        compare_evaluation_reports(report(), report(), methods=methods)


@pytest.mark.parametrize("max_drop", [-0.01, 1.01, True, "0.1", float("nan"), float("inf")])
def test_threshold_rejects_invalid_numbers(max_drop):
    with pytest.raises(ValueError, match="max_drop"):
        compare_evaluation_reports(report(), report(), max_drop=max_drop)


@pytest.mark.parametrize("field,value", [
    ("id", "another"), ("version", 2), ("fingerprint", "b" * 64),
    ("synthetic", False), ("documents", 3),
])
def test_changed_dataset_provenance_is_incompatible(field, value):
    current = report()
    current["dataset"][field] = value
    with pytest.raises(ValueError, match=f"dataset.{field}"):
        compare_evaluation_reports(report(), current)


@pytest.mark.parametrize("field,value", [
    ("chunk_size", 260), ("chunk_overlap", 30), ("chunk_strategy", "fixed"),
    ("candidates", 21),
])
def test_changed_retrieval_parameters_are_incompatible(field, value):
    current = report()
    current["config"][field] = value
    with pytest.raises(ValueError, match=f"config.{field}"):
        compare_evaluation_reports(report(), current)


@pytest.mark.parametrize("method,field,value", [
    ("vector", "embedding_provider", "OtherEmbeddings"),
    ("rrf", "embedding_model", "other-model"),
    ("rrf", "rrf_k", 20),
    ("rerank", "reranker", "OtherReranker"),
    ("rerank", "rerank_provider", "another"),
    ("rerank", "rerank_model", "other-reranker"),
])
def test_selected_methods_require_the_same_relevant_model_identity(method, field, value):
    baseline, current = report(methods=METHODS), report(methods=METHODS)
    current["config"][field] = value
    with pytest.raises(ValueError, match=f"config.{field}"):
        compare_evaluation_reports(baseline, current, methods=[method])
    assert compare_evaluation_reports(baseline, current, methods=["bm25"])["passed"]


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r.update(schema_version=True), "schema_version"),
    (lambda r: r.update(schema_version=2), "schema_version"),
    (lambda r: r["dataset"].update(fingerprint="bad"), "fingerprint"),
    (lambda r: r["dataset"].update(answerable=0, unanswerable=3), "no answerable"),
    (lambda r: r["dataset"].update(queries=4), "query counts"),
    (lambda r: r["config"].update(k=True), "config.k"),
    (lambda r: r["config"].update(chunk_strategy={}), "chunk_strategy"),
    (lambda r: r["metrics"]["bm25"].update(mrr=True), "finite number"),
    (lambda r: r["metrics"]["bm25"].update(mrr=float("nan")), "finite number"),
    (lambda r: r["metrics"]["bm25"].update(mrr=float("inf")), "finite number"),
    (lambda r: r["metrics"]["bm25"].update(mrr=-0.1), "finite number"),
    (lambda r: r["metrics"]["bm25"].update(mrr=1.1), "finite number"),
    (lambda r: r["metrics"].update(bm25=None), "must be an object"),
    (lambda r: r["metrics"]["bm25"].pop("mrr"), "all five"),
    (lambda r: r["skipped"].update(bm25="disabled"), "skipped and scored"),
    (lambda r: r["results"].pop(), "dataset query count"),
    (lambda r: r["results"][1].update(query_id="q2"), "duplicate query"),
    (lambda r: r["results"][0].update(answerable=1), "must be boolean"),
    (lambda r: r["results"][2].update(metrics={}), "unanswerable"),
    (lambda r: r["results"][0].update(relevant_ids=[]), "list of identifiers"),
    (lambda r: r["results"][0]["rankings"].update(bm25=["same", "same"]), "duplicate"),
    (lambda r: r["results"][0]["metrics"]["bm25"].update(mrr=0.5), "match rankings"),
    (lambda r: r["metrics"]["bm25"].update(mrr=0.5), "per-query average"),
])
def test_malformed_or_stale_reports_fail_instead_of_passing(mutation, match):
    broken = report()
    mutation(broken)
    with pytest.raises(ValueError, match=match):
        compare_evaluation_reports(report(), broken)


def test_query_identity_and_answerability_must_remain_comparable():
    current = report()
    current["results"][0]["query_id"] = "changed-id"
    with pytest.raises(ValueError, match="query identifiers"):
        compare_evaluation_reports(report(), current)
    current = report()
    first, unanswered = current["results"][0], current["results"][2]
    first["query_id"], unanswered["query_id"] = unanswered["query_id"], first["query_id"]
    with pytest.raises(ValueError, match="answerability"):
        compare_evaluation_reports(report(), current)


def test_missed_evidence_and_empty_rankings_are_valid_regressions():
    current = report()
    for row in current["results"][:2]:
        row["rankings"]["bm25"] = []
        row["metrics"]["bm25"] = ranking_metrics([], set(row["relevant_ids"]), 2)
    current["metrics"]["bm25"] = dict.fromkeys(METRICS, 0.0)
    comparison = compare_evaluation_reports(report(), current)
    assert not comparison["passed"]
    assert len(comparison["regressions"]) == 5
    assert len(comparison["query_regressions"]) == 10


@pytest.mark.parametrize("broken_side", ["baseline", "current"])
@pytest.mark.parametrize("missing", ["skip", "scored", "bm25"])
def test_incomplete_method_coverage_cannot_silently_shrink_the_gate(broken_side, missing):
    methods = ("bm25",) if missing == "skip" else METHODS
    baseline, current = report(methods=methods), report(methods=methods)
    broken = baseline if broken_side == "baseline" else current
    if missing == "skip":
        broken["skipped"].pop("vector")
    else:
        method = "bm25" if missing == "bm25" else "vector"
        broken["metrics"].pop(method)
        if missing == "bm25":
            broken["skipped"][method] = "not_enabled"
        for row in broken["results"]:
            if row["answerable"]:
                row["metrics"].pop(method)
                row["rankings"].pop(method)
    with pytest.raises(ValueError, match="score bm25 and account for every retrieval method"):
        compare_evaluation_reports(baseline, current, methods=["bm25"])


@pytest.mark.parametrize("broken_side", ["baseline", "current"])
@pytest.mark.parametrize("method", METHODS)
def test_rankings_cannot_exceed_the_method_candidate_budget(broken_side, method):
    baseline, current = report(methods=METHODS), report(methods=METHODS)
    for candidate in (baseline, current):
        candidate["config"]["candidates"] = 2
        candidate["dataset"]["chunks"] = 6
    broken = baseline if broken_side == "baseline" else current
    length = 5 if method == "rrf" else 3
    row = broken["results"][0]
    ranking = [f"noise-{index}" for index in range(length - 1)] + ["q2-target"]
    row["rankings"][method] = ranking
    row["metrics"][method] = ranking_metrics(ranking, {"q2-target"}, 2)
    broken["metrics"][method] = {
        metric: sum(result["metrics"][method][metric] for result in broken["results"][:2]) / 2
        for metric in METRICS
    }
    with pytest.raises(ValueError, match="candidate budget"):
        compare_evaluation_reports(baseline, current)


def test_rrf_may_contain_both_candidate_lists_up_to_twice_the_single_method_budget():
    baseline, current = report(methods=METHODS), report(methods=METHODS)
    for candidate in (baseline, current):
        candidate["config"]["candidates"] = 2
    current["results"][0]["rankings"]["rrf"] = [
        "q2-target", "q2-noise", "extra-noise-1", "extra-noise-2",
    ]
    comparison = compare_evaluation_reports(baseline, current)
    assert comparison["passed"] is True
    assert comparison["regressions"] == []
