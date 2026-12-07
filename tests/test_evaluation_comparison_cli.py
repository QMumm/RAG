"""Exercise the regression gate through the evaluation command's public interface."""

import copy
import json
import runpy
from pathlib import Path

import pytest

from rag_learning import evaluation

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs/evaluation-baseline.json"


@pytest.fixture
def comparison_cli(tmp_path, monkeypatch):
    report = json.loads(BASELINE.read_text(encoding="utf-8"))
    baseline = tmp_path / "baseline.json"
    baseline.write_bytes(BASELINE.read_bytes())
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: report)
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    return cli, baseline, report


def degrade_first_query(report):
    row = report["results"][0]
    ranked = row["rankings"]["bm25"]
    row["rankings"]["bm25"] = ranked[1:] + ranked[:1]
    row["metrics"]["bm25"] = evaluation.ranking_metrics(
        row["rankings"]["bm25"], set(row["relevant_ids"]), report["config"]["k"],
    )
    rows = [row for row in report["results"] if row["answerable"]]
    report["metrics"]["bm25"] = {
        key: sum(row["metrics"]["bm25"][key] for row in rows) / len(rows)
        for key in report["metrics"]["bm25"]
    }


def test_cli_compares_identical_reports_and_writes_both_outputs(comparison_cli, tmp_path, capsys):
    cli, baseline, report = comparison_cli
    output = tmp_path / "nested/current.json"
    comparison_output = tmp_path / "nested/diff.json"
    before = baseline.read_bytes()

    assert cli([
        "--lexical-only", "--baseline", str(baseline), "--output", str(output),
        "--comparison-output", str(comparison_output),
    ]) == 0

    comparison = json.loads(comparison_output.read_text(encoding="utf-8"))
    assert comparison["passed"] is True
    assert comparison["methods"] == ["bm25"]
    assert comparison["regressions"] == comparison["query_regressions"] == []
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert baseline.read_bytes() == before
    assert "Baseline check: PASSED" in capsys.readouterr().out


def test_cli_fails_real_ranking_regressions_and_retains_diagnostics(
    comparison_cli, tmp_path, capsys,
):
    cli, baseline, report = comparison_cli
    degrade_first_query(report)
    output = tmp_path / "current.json"
    comparison_output = tmp_path / "diff.json"

    assert cli([
        "--lexical-only", "--baseline", str(baseline), "--output", str(output),
        "--comparison-output", str(comparison_output),
    ]) == 1

    comparison = json.loads(comparison_output.read_text(encoding="utf-8"))
    assert comparison["passed"] is False
    assert {row["query_id"] for row in comparison["query_regressions"]} == {"q001"}
    assert comparison["regressions"]
    assert json.loads(output.read_text(encoding="utf-8")) == report
    stdout = capsys.readouterr().out
    assert "Baseline check: FAILED" in stdout
    assert "q001 bm25/" in stdout


def test_cli_accepts_explicit_absolute_tolerance_and_method_selection(
    comparison_cli, tmp_path,
):
    cli, baseline, report = comparison_cli
    degrade_first_query(report)
    comparison_output = tmp_path / "diff.json"
    assert cli([
        "--lexical-only", "--baseline", str(baseline), "--max-drop", "0.05",
        "--compare-method", "bm25", "--comparison-output", str(comparison_output),
    ]) == 0
    comparison = json.loads(comparison_output.read_text(encoding="utf-8"))
    assert comparison["passed"] is True
    assert comparison["max_drop"] == 0.05
    assert comparison["regressions"] == []
    assert comparison["query_regressions"]


@pytest.mark.parametrize("option", ["--output", "--comparison-output"])
def test_cli_cannot_overwrite_the_baseline(comparison_cli, option):
    cli, baseline, _ = comparison_cli
    before = baseline.read_bytes()
    with pytest.raises(SystemExit) as error:
        cli(["--lexical-only", "--baseline", str(baseline), option, str(baseline)])
    assert error.value.code == 2
    assert baseline.read_bytes() == before


def test_cli_requires_distinct_output_files(comparison_cli, tmp_path):
    cli, baseline, _ = comparison_cli
    output = tmp_path / "same.json"
    with pytest.raises(SystemExit) as error:
        cli([
            "--lexical-only", "--baseline", str(baseline), "--output", str(output),
            "--comparison-output", str(output),
        ])
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("args", [
    ["--max-drop", "nan"], ["--max-drop", "inf"], ["--max-drop", "-0.1"],
    ["--max-drop", "1.1"], ["--compare-method", "vector"],
    ["--compare-method", "bm25", "--compare-method", "bm25"],
])
def test_invalid_gate_options_fail_before_provider_initialization(
    comparison_cli, monkeypatch, args,
):
    from rag_learning import providers

    cli, baseline, _ = comparison_cli
    monkeypatch.setattr(
        providers, "create_embedder", lambda _: pytest.fail("Invalid comparison invoked a model"),
    )
    with pytest.raises(SystemExit) as error:
        cli(["--baseline", str(baseline), *args])
    assert error.value.code == 2


@pytest.mark.parametrize("args", [
    ["--max-drop", "0"], ["--compare-method", "bm25"], ["--comparison-output", "diff.json"],
])
def test_comparison_options_require_a_baseline(comparison_cli, args):
    cli, _, _ = comparison_cli
    with pytest.raises(SystemExit) as error:
        cli(["--lexical-only", *args])
    assert error.value.code == 2


@pytest.mark.parametrize("content", [b"not json", b"\xff", b"[]"])
def test_cli_rejects_invalid_baselines_without_replacing_existing_output(
    comparison_cli, tmp_path, content,
):
    cli, baseline, _ = comparison_cli
    baseline.write_bytes(content)
    output = tmp_path / "current.json"
    output.write_text("previous report", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli(["--lexical-only", "--baseline", str(baseline), "--output", str(output)])
    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == "previous report"


def test_cli_reports_incompatible_experiments_and_still_writes_current_report(
    comparison_cli, tmp_path, capsys,
):
    cli, baseline, report = comparison_cli
    report["dataset"]["fingerprint"] = "f" * 64
    output = tmp_path / "current.json"
    comparison_output = tmp_path / "diff.json"
    with pytest.raises(SystemExit) as error:
        cli([
            "--lexical-only", "--baseline", str(baseline), "--output", str(output),
            "--comparison-output", str(comparison_output),
        ])
    assert error.value.code == 2
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not comparison_output.exists()
    assert "Baseline check: PASSED" not in capsys.readouterr().out


def test_cli_does_not_modify_its_evaluated_report(comparison_cli):
    cli, baseline, report = comparison_cli
    before = copy.deepcopy(report)
    assert cli(["--lexical-only", "--baseline", str(baseline)]) == 0
    assert report == before


def test_gate_catches_an_actual_retriever_ranking_regression(tmp_path, monkeypatch):
    original_search = evaluation.BM25Retriever.search

    def reversed_search(self, question, limit):
        return list(reversed(original_search(self, question, limit)))

    monkeypatch.setattr(evaluation.BM25Retriever, "search", reversed_search)
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    comparison_output = tmp_path / "regressed-comparison.json"
    assert cli([
        "--lexical-only", "--baseline", str(BASELINE),
        "--comparison-output", str(comparison_output),
    ]) == 1
    comparison = json.loads(comparison_output.read_text(encoding="utf-8"))
    assert comparison["passed"] is False
    assert comparison["metrics"]["bm25"]["ndcg"]["current"] < 0.5
    assert comparison["query_regressions"]
