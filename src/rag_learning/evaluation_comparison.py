"""Validate comparable evaluation reports and locate retrieval metric regressions."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .evaluation import EvaluationOptions, ranking_metrics

_METHODS = ("bm25", "vector", "rrf", "rerank")
_METRICS = ("precision", "recall", "ndcg", "hit_rate", "mrr")
_CONFIG = ("chunk_size", "chunk_overlap", "chunk_strategy", "candidates", "k")
_DATASET = (
    "id", "version", "fingerprint", "synthetic", "documents", "queries", "answerable",
    "unanswerable",
)
_TOLERANCE = 1e-12


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer at least {minimum}")
    return value


def _score(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    return result


def _scores(value: object, field: str) -> dict[str, float]:
    values = _object(value, field)
    if set(values) != set(_METRICS):
        raise ValueError(f"{field} must contain all five retrieval metrics")
    return {key: _score(values[key], f"{field}.{key}") for key in _METRICS}


def _ids(value: object, field: str, *, nonempty: bool = False) -> list[str]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{field} must be a list of identifiers")
    identifiers = [_text(item, field) for item in value]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{field} contains duplicate identifiers")
    return identifiers


def _validate_report(report: object, label: str) -> tuple[dict, dict, dict, dict]:
    report = _object(report, label)
    if type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        raise ValueError(f"{label}.schema_version must be 1")
    dataset = _object(report.get("dataset"), f"{label}.dataset")
    _text(dataset.get("id"), f"{label}.dataset.id")
    _integer(dataset.get("version"), f"{label}.dataset.version", minimum=1)
    fingerprint = dataset.get("fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError(f"{label}.dataset.fingerprint must be a SHA-256 hex digest")
    if type(dataset.get("synthetic")) is not bool:
        raise ValueError(f"{label}.dataset.synthetic must be a boolean")
    for key in ("documents", "queries", "chunks"):
        _integer(dataset.get(key), f"{label}.dataset.{key}", minimum=1)
    for key in ("answerable", "unanswerable"):
        _integer(dataset.get(key), f"{label}.dataset.{key}")
    if dataset["answerable"] + dataset["unanswerable"] != dataset["queries"]:
        raise ValueError(f"{label}.dataset query counts do not agree")
    if dataset["answerable"] == 0:
        raise ValueError(f"{label} has no answerable queries to compare")

    config = _object(report.get("config"), f"{label}.config")
    for key in ("chunk_size", "candidates", "k"):
        _integer(config.get(key), f"{label}.config.{key}", minimum=1)
    _integer(config.get("chunk_overlap"), f"{label}.config.chunk_overlap")
    _integer(config.get("rrf_k"), f"{label}.config.rrf_k")
    _text(config.get("chunk_strategy"), f"{label}.config.chunk_strategy")
    EvaluationOptions(**{key: config.get(key) for key in (*_CONFIG, "rrf_k")}).validate()

    raw_metrics = _object(report.get("metrics"), f"{label}.metrics")
    skipped = _object(report.get("skipped"), f"{label}.skipped")
    if not raw_metrics or not set(raw_metrics).issubset(_METHODS):
        raise ValueError(f"{label}.metrics must contain known scored methods")
    if not set(skipped).issubset(_METHODS) or set(skipped) & set(raw_metrics):
        raise ValueError(f"{label} has inconsistent skipped and scored methods")
    if "bm25" not in raw_metrics or set(skipped) | set(raw_metrics) != set(_METHODS):
        raise ValueError(f"{label} must score bm25 and account for every retrieval method")
    for reason in skipped.values():
        _text(reason, f"{label}.skipped reason")
    metrics = {
        method: _scores(values, f"{label}.metrics.{method}")
        for method, values in raw_metrics.items()
    }
    if set(metrics) & {"vector", "rrf", "rerank"}:
        _text(config.get("embedding_provider"), f"{label}.config.embedding_provider")
        if "embedding_model" not in config:
            raise ValueError(f"{label}.config.embedding_model is missing")
        if config["embedding_model"] is not None:
            _text(config["embedding_model"], f"{label}.config.embedding_model")
    if "rerank" in metrics:
        _text(config.get("reranker"), f"{label}.config.reranker")
        for key in ("rerank_provider", "rerank_model"):
            if key in config and config[key] is not None:
                _text(config[key], f"{label}.config.{key}")

    results = report.get("results")
    if not isinstance(results, list) or len(results) != dataset["queries"]:
        raise ValueError(f"{label}.results must match the dataset query count")
    rows: dict[str, dict] = {}
    answerable = 0
    for raw_row in results:
        row = _object(raw_row, f"{label}.results entry")
        query_id = _text(row.get("query_id"), f"{label}.results.query_id")
        if query_id in rows:
            raise ValueError(f"{label}.results contains duplicate query identifiers")
        if type(row.get("answerable")) is not bool:
            raise ValueError(f"{label}.results.answerable must be boolean")
        rows[query_id] = row
        if not row["answerable"]:
            if row.get("metrics") is not None:
                raise ValueError(f"{label} assigns metrics to an unanswerable query")
            continue
        answerable += 1
        relevant = _ids(row.get("relevant_ids"), f"{label}.results.relevant_ids", nonempty=True)
        rankings = _object(row.get("rankings"), f"{label}.results.rankings")
        row_metrics = _object(row.get("metrics"), f"{label}.results.metrics")
        if set(rankings) != set(metrics) or set(row_metrics) != set(metrics):
            raise ValueError(f"{label}.results methods do not match summary methods")
        if len(relevant) > dataset["chunks"]:
            raise ValueError(f"{label}.results relevance exceeds the chunk count")
        for method in metrics:
            ranking = _ids(rankings[method], f"{label}.results.rankings.{method}")
            candidate_limit = config["candidates"] * (2 if method == "rrf" else 1)
            if len(ranking) > min(dataset["chunks"], candidate_limit):
                raise ValueError(f"{label}.results ranking exceeds its chunk or candidate budget")
            values = _scores(row_metrics[method], f"{label}.results.metrics.{method}")
            expected = ranking_metrics(ranking, set(relevant), config["k"])
            if any(abs(values[key] - expected[key]) > _TOLERANCE for key in _METRICS):
                raise ValueError(f"{label}.results metrics do not match rankings and relevance")
    if answerable != dataset["answerable"]:
        raise ValueError(f"{label}.results answerable count does not agree with metadata")
    for method, values in metrics.items():
        for metric, summary in values.items():
            mean = sum(
                row["metrics"][method][metric] for row in rows.values() if row["answerable"]
            ) / answerable
            if abs(mean - summary) > _TOLERANCE:
                raise ValueError(f"{label}.metrics does not match the per-query average")
    return dataset, config, metrics, rows


def compare_evaluation_reports(
    baseline: dict, current: dict, *, max_drop: float = 0.0,
    methods: Sequence[str] | None = None,
) -> dict:
    """Compare compatible reports without model calls or changes to either input.

    An absolute decrease above ``max_drop`` fails the gate; numerical differences
    within 1e-12 are ignored. Per-query decreases are diagnostic and do not decide
    the gate. Invalid or incompatible reports raise ValueError instead of passing.
    """
    max_drop = _score(max_drop, "max_drop")
    base_dataset, base_config, base_metrics, base_rows = _validate_report(baseline, "baseline")
    now_dataset, now_config, now_metrics, now_rows = _validate_report(current, "current")
    if methods is None:
        selected = [method for method in _METHODS if method in base_metrics]
    else:
        if (
            isinstance(methods, (str, bytes)) or not isinstance(methods, Sequence)
            or not methods or any(not isinstance(method, str) for method in methods)
            or len(set(methods)) != len(methods) or not set(methods).issubset(_METHODS)
        ):
            raise ValueError("methods must be a nonempty sequence of unique known methods")
        selected = [method for method in _METHODS if method in methods]
    for method in selected:
        if method not in base_metrics or method not in now_metrics:
            raise ValueError(f"Selected method {method} must be scored in both reports")
    for key in _DATASET:
        if base_dataset[key] != now_dataset[key]:
            raise ValueError(f"Reports have different dataset.{key}")
    comparable_config = list(_CONFIG)
    if set(selected) & {"vector", "rrf", "rerank"}:
        comparable_config.extend(("embedding_provider", "embedding_model"))
    if set(selected) & {"rrf", "rerank"}:
        comparable_config.append("rrf_k")
    if "rerank" in selected:
        comparable_config.extend(("reranker", "rerank_provider", "rerank_model"))
    for key in comparable_config:
        if base_config.get(key) != now_config.get(key):
            raise ValueError(f"Reports have different config.{key}")
    if set(base_rows) != set(now_rows) or any(
        row["answerable"] != now_rows[query_id]["answerable"]
        for query_id, row in base_rows.items()
    ):
        raise ValueError("Reports have different query identifiers or answerability")

    regressions: list[dict] = []
    comparison: dict[str, dict] = {}
    for method in selected:
        comparison[method] = {}
        for metric in _METRICS:
            before, after = base_metrics[method][metric], now_metrics[method][metric]
            delta = after - before
            passed = delta >= -max_drop - _TOLERANCE
            entry = {"baseline": before, "current": after, "delta": delta}
            comparison[method][metric] = {**entry, "passed": passed}
            if not passed:
                regressions.append({"method": method, "metric": metric, **entry})
    query_regressions = []
    for query_id in sorted(base_rows):
        if not base_rows[query_id]["answerable"]:
            continue
        for method in selected:
            for metric in _METRICS:
                before = float(base_rows[query_id]["metrics"][method][metric])
                after = float(now_rows[query_id]["metrics"][method][metric])
                if after - before < -_TOLERANCE:
                    query_regressions.append({
                        "query_id": query_id, "method": method, "metric": metric,
                        "baseline": before, "current": after, "delta": after - before,
                    })
    return {
        "schema_version": 1, "passed": not regressions,
        "dataset": {key: base_dataset[key] for key in ("id", "version", "fingerprint")},
        "methods": selected, "max_drop": max_drop, "metrics": comparison,
        "regressions": regressions, "query_regressions": query_regressions,
    }
