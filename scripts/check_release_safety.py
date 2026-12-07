"""Reject tracked local state and common provider credentials before release."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
KEY_ASSIGNMENT = re.compile(
    r"(?m)^[ \t]*(?:export[ \t]+)?(?:OPENAI_API_KEY|COHERE_API_KEY|GENERATION_API_KEY|EMBEDDING_API_KEY)[ \t]*[:=]"
    r"[ \t]*([^\r\n]*?)[ \t]*(?:#.*)?$"
)
PLACEHOLDERS = (
    "your-",
    "replace-",
    "change-me",
    "placeholder",
    "example",
    "dummy",
    "fake",
    "test",
    "<",
    "${",
)
MODEL_SUFFIXES = {".pt", ".bin", ".safetensors"}
PRIVATE_KEY_SUFFIXES = {".pem", ".p12", ".pfx"}


def unsafe_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    parsed = PurePosixPath(normalized)
    parts = tuple(part.lower() for part in parsed.parts)
    name = parsed.name.lower()
    suffix = parsed.suffix.lower()

    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    if parts[:2] in {("data", "uploads"), ("data", "chroma")}:
        return True
    if parts[0:1] in {("uploads",), ("chroma",), ("models",)}:
        return True
    if suffix in {".sqlite3", ".db", ".pem", ".p12", ".pfx"} | MODEL_SUFFIXES:
        return True
    return (
        name in {"id_rsa", "id_ed25519", "secrets.json", "credentials.json", "model-settings.json"}
        or (name.startswith(".model-settings-") and name.endswith(".tmp"))
    )


def contains_provider_secret(text: str) -> bool:
    for match in KEY_ASSIGNMENT.finditer(text):
        value = match.group(1).strip().strip("\"'").strip()
        if value and not value.lower().startswith(PLACEHOLDERS):
            return True
    return False


def contains_provider_secret_file(path: Path) -> bool:
    """Scan a text file line by line without skipping large tracked files."""
    with path.open("r", encoding="utf-8", errors="ignore") as contents:
        return any(contains_provider_secret(line) for line in contents)


def main() -> int:
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Release safety check could not list tracked files: {exc}")
        return 2

    unsafe: list[str] = []
    for raw_path in result.stdout.split(b"\0"):
        if not raw_path:
            continue
        relative = raw_path.decode("utf-8", errors="replace").replace("\\", "/")
        if unsafe_path(relative):
            unsafe.append(relative)
            continue

        candidate = ROOT / PurePosixPath(relative)
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            if contains_provider_secret_file(candidate):
                unsafe.append(relative)
        except OSError:
            continue

    if unsafe:
        print("Release safety check failed. Remove local state or provider credentials from:")
        for path in sorted(set(unsafe)):
            print(f"  - {path}")
        return 1

    print("Release safety check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
