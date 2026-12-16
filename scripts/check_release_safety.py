"""Check tracked files, non-ignored new files and staged changes before release."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
KEY_ASSIGNMENT = re.compile(
    r"(?m)^[ \t]*(?:export[ \t]+)?"
    r"(?:OPENAI_API_KEY|COHERE_API_KEY|GENERATION_API_KEY|EMBEDDING_API_KEY)[ \t]*[:=]"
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
LOCAL_DIRECTORIES = {".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
DATABASE_SUFFIXES = {
    extension + sidecar
    for extension in (".sqlite3", ".db")
    for sidecar in ("", "-wal", "-shm", "-journal")
}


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
    if parts[0:1] in {("uploads",), ("chroma",), ("models",), (".codex",)}:
        return True
    if parts[:2] in {("frontend", "dist"), ("frontend", ".vite")}:
        return True
    if suffix in {".tsbuildinfo", ".pyc"}:
        return True
    if LOCAL_DIRECTORIES.intersection(parts):
        return True
    if suffix in DATABASE_SUFFIXES | PRIVATE_KEY_SUFFIXES | MODEL_SUFFIXES:
        return True
    return name in {
        "id_rsa",
        "id_ed25519",
        "secrets.json",
        "credentials.json",
        "model-settings.json",
    } or (name.startswith(".model-settings-") and name.endswith(".tmp"))


def contains_provider_secret(text: str) -> bool:
    for match in KEY_ASSIGNMENT.finditer(text):
        value = match.group(1).strip().strip("\"'").strip()
        if value and not value.lower().startswith(PLACEHOLDERS):
            return True
    return False


def contains_provider_secret_file(path: Path) -> bool:
    """Scan a text file line by line without skipping large files."""
    with path.open("r", encoding="utf-8", errors="ignore") as contents:
        return any(contains_provider_secret(line) for line in contents)


def git_paths(*args: str) -> set[str]:
    result = subprocess.run(["git", *args, "-z"], cwd=ROOT, check=True, capture_output=True)
    return {path.decode("utf-8") for path in result.stdout.split(b"\0") if path}


def staged_contains_provider_secret(relative: str) -> bool:
    command = ["git", "cat-file", "blob", f":{relative}"]
    with subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", errors="ignore"
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            if contains_provider_secret(line):
                return True
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    return False


def main() -> int:
    try:
        paths = git_paths("ls-files", "--cached", "--others", "--exclude-standard")
        # A working tree edit or deletion can hide a secret that is still staged.
        staged = git_paths("diff", "--cached", "--name-only", "--no-renames", "--diff-filter=AMT")
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        print(f"Release safety check could not list release candidates: {exc}")
        return 2

    unsafe: list[str] = []
    for relative in sorted(paths):
        if unsafe_path(relative):
            unsafe.append(relative)
            continue

        candidate = ROOT / PurePosixPath(relative)
        try:
            if relative in staged and staged_contains_provider_secret(relative):
                unsafe.append(relative)
            elif (
                not candidate.is_symlink()
                and candidate.is_file()
                and contains_provider_secret_file(candidate)
            ):
                unsafe.append(relative)
        except (OSError, subprocess.CalledProcessError):
            print(f"Release safety check could not read: {relative}")
            return 2

    if unsafe:
        print("Release safety check failed. Review local files or provider credentials in:")
        for path in unsafe:
            print(f"  - {path}")
        return 1

    print(f"Release safety check passed ({len(paths)} tracked or non-ignored new files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
