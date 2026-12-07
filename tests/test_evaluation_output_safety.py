"""Evaluation reports must never replace the manifest or its source documents."""

import runpy
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs/evaluation-baseline.json"


@pytest.fixture
def dataset_copy(tmp_path):
    directory = tmp_path / "dataset"
    shutil.copytree(ROOT / "data/evaluation/v1", directory)
    return directory


@pytest.mark.parametrize("option", ["--output", "--comparison-output"])
@pytest.mark.parametrize("filename", ["manifest.json", "retrieval.md"])
def test_reports_cannot_overwrite_dataset_inputs(dataset_copy, option, filename):
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    destination = dataset_copy / filename
    before = {path.name: path.read_bytes() for path in dataset_copy.iterdir() if path.is_file()}

    with pytest.raises(SystemExit) as error:
        cli([
            "--lexical-only", "--dataset", str(dataset_copy / "manifest.json"),
            "--baseline", str(BASELINE), option, str(destination),
        ])

    assert error.value.code == 2
    assert before == {
        path.name: path.read_bytes() for path in dataset_copy.iterdir() if path.is_file()
    }


def test_report_alias_to_source_is_rejected_before_provider_calls(
    dataset_copy, tmp_path, monkeypatch,
):
    from rag_learning import providers

    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    source = dataset_copy / "retrieval.md"
    alias = tmp_path / "report.json"
    alias.hardlink_to(source)
    before = source.read_bytes()
    invoked = []

    def unexpected_provider(_):
        invoked.append(True)
        raise ValueError("An output collision must be rejected before calling a model")

    monkeypatch.setattr(providers, "create_embedder", unexpected_provider)
    with pytest.raises(SystemExit) as error:
        cli(["--dataset", str(dataset_copy / "manifest.json"), "--output", str(alias)])

    assert error.value.code == 2
    assert invoked == []
    assert alias.read_bytes() == source.read_bytes() == before


def test_report_can_be_written_beside_dataset_inputs(dataset_copy):
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    report = dataset_copy / "results.json"
    manifest = dataset_copy / "manifest.json"
    before = manifest.read_bytes()

    assert cli(["--lexical-only", "--dataset", str(manifest), "--output", str(report)]) == 0
    assert report.exists()
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("alias", [False, True])
def test_model_evaluation_cannot_replace_its_saved_settings(tmp_path, monkeypatch, alias):
    from rag_learning import providers
    from rag_learning.config import Settings
    from rag_learning.model_settings import save_model_settings, settings_path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "runtime"))
    settings = Settings(data_dir=tmp_path / "runtime")
    save_model_settings(settings)
    configuration = settings_path(settings)
    before = configuration.read_bytes()
    output = configuration
    if alias:
        output = tmp_path / "report.json"
        output.hardlink_to(configuration)
    calls = []

    def unexpected_provider(_):
        calls.append(True)
        raise ValueError("Configuration collision must be rejected before model creation")

    monkeypatch.setattr(providers, "create_embedder", unexpected_provider)
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    with pytest.raises(SystemExit) as error:
        cli(["--output", str(output)])

    assert error.value.code == 2
    assert calls == []
    assert configuration.read_bytes() == before
