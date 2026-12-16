import subprocess

import pytest

from scripts import check_release_safety
from scripts.check_release_safety import (
    contains_provider_secret,
    contains_provider_secret_file,
    unsafe_path,
)


def test_release_check_rejects_local_state_and_credentials():
    unsafe_files = [
        ".env",
        "frontend/.env.local",
        "data/uploads/private.pdf",
        "data/chroma/index.bin",
        "data/rag.sqlite3",
        "data/rag.sqlite3-wal",
        "data/rag.sqlite3-shm",
        "data/rag.sqlite3-journal",
        "local.db-wal",
        ".codex/config.toml",
        ".venv/pyvenv.cfg",
        "venv/pyvenv.cfg",
        "tests/__pycache__/example.pyc",
        "frontend/.vite/deps/chunk.js",
        "frontend/dist/index.html",
        "frontend/node_modules/dependency/index.js",
        "frontend/tsconfig.tsbuildinfo",
        "models/weights.safetensors",
        "keys/service.pem",
        "data/model-settings.json",
        "custom-data/model-settings.json",
        "data/.model-settings-random.tmp",
    ]

    assert all(unsafe_path(path) for path in unsafe_files)


def test_release_check_allows_example_config_and_source_data():
    safe_files = [
        ".env.example",
        "data/examples/rag_intro.md",
        "data/evaluation/v1/manifest.json",
        "frontend/package-lock.json",
        "scripts/evaluate.py",
        "tests/test_api.py",
    ]

    assert not any(unsafe_path(path) for path in safe_files)


def test_release_check_flags_non_placeholder_provider_keys():
    openai_key_name = "OPENAI" + "_API_KEY"
    cohere_key_name = "COHERE" + "_API_KEY"
    assert contains_provider_secret(f"{openai_key_name}=sk-live-secret")
    assert contains_provider_secret(f'export {cohere_key_name}: "actual-secret"')
    for prefix in ("GENERATION", "EMBEDDING"):
        assert contains_provider_secret(f"{prefix}_API_KEY=actual-secret")


def test_release_check_allows_empty_or_placeholder_provider_keys():
    assert not contains_provider_secret("OPENAI_API_KEY=\nCOHERE_API_KEY=your-cohere-key\n")


def test_release_check_scans_large_text_files(tmp_path):
    candidate = tmp_path / "large-config.txt"
    candidate.write_bytes(b"#" * 2_000_001 + b"\nOPENAI_API_KEY=sk-live-secret\n")

    assert candidate.stat().st_size > 2_000_000
    assert contains_provider_secret_file(candidate)


@pytest.fixture
def release_repo(tmp_path, monkeypatch):
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    rules = (check_release_safety.ROOT / ".gitignore").read_bytes()
    (tmp_path / ".gitignore").write_bytes(rules)
    monkeypatch.setattr(check_release_safety, "ROOT", tmp_path)
    return tmp_path


def test_release_check_includes_new_files_but_excludes_local_state(release_repo, capsys):
    (release_repo / ".env").write_text("OPENAI_API_KEY=private-value")
    (release_repo / "rag.sqlite3-wal").touch()
    (release_repo / ".codex").mkdir()
    (release_repo / ".codex/config.toml").touch()
    (release_repo / ".env.example").write_text("OPENAI_API_KEY=your-key")
    assert check_release_safety.main() == 0

    draft = release_repo / "新 配置.txt"
    draft.write_text("GENERATION_API_KEY=private-value")
    assert check_release_safety.main() == 1
    output = capsys.readouterr().out
    assert draft.name in output
    assert "private-value" not in output


def test_release_check_rejects_force_added_ignored_file(release_repo, capsys):
    (release_repo / "local.db-shm").touch()
    subprocess.run(["git", "add", "-f", "local.db-shm"], cwd=release_repo, check=True)
    assert check_release_safety.main() == 1
    assert "local.db-shm" in capsys.readouterr().out


def test_release_check_reports_incomplete_scan(release_repo, monkeypatch, capsys):
    def unreadable(path):
        raise PermissionError("private details")

    monkeypatch.setattr(check_release_safety, "contains_provider_secret_file", unreadable)
    assert check_release_safety.main() == 2
    output = capsys.readouterr().out
    assert ".gitignore" in output
    assert "private details" not in output


@pytest.mark.parametrize("deleted", [False, True])
def test_release_check_reads_staged_version_after_local_edit(release_repo, capsys, deleted):
    draft = release_repo / "notes.txt"
    draft.write_text("EMBEDDING_API_KEY=private-value\n")
    subprocess.run(["git", "add", draft.name], cwd=release_repo, check=True)
    if deleted:
        draft.unlink()
    else:
        draft.write_text("EMBEDDING_API_KEY=\n")
    assert check_release_safety.main() == 1
    output = capsys.readouterr().out
    assert draft.name in output
    assert "private-value" not in output
