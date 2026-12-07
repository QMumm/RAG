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
