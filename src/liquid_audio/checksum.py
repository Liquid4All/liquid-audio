from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

_HEX_DIGITS = frozenset("0123456789abcdef")


def _normalize_sha256(digest: str, rel_path: str) -> str:
    if not isinstance(digest, str):
        raise TypeError(f"Expected a SHA-256 hex string for '{rel_path}', got {type(digest).__name__}.")
    normalized = digest.strip().lower()
    if normalized.startswith("sha256:"):
        normalized = normalized.removeprefix("sha256:").strip()
    if len(normalized) != 64 or any(c not in _HEX_DIGITS for c in normalized):
        raise ValueError(f"Invalid SHA-256 digest for '{rel_path}': {digest!r}")
    return normalized


def _validate_relative_path(rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Invalid manifest path: {rel_path!r}")
    # Support POSIX-style manifest paths portably and reject traversal / absolute paths.
    posix_path = PurePosixPath(rel_path.replace("\\", "/"))
    native_path = Path(rel_path)
    if (
        posix_path.is_absolute()
        or native_path.is_absolute()
        or not posix_path.parts
        or posix_path.parts == (".",)
        or ".." in posix_path.parts
    ):
        raise ValueError(f"Manifest path must be a relative path inside the model directory: {rel_path!r}")
    return Path(*posix_path.parts)


def load_checksum_manifest(manifest_path: str | Path) -> dict[str, str]:
    """Load a relative-path -> SHA-256 mapping from a JSON or sha256sum-format manifest file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checksum manifest file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.lstrip()

    if path.suffix.lower() == ".json" or stripped.startswith("{"):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"JSON checksum manifest must be an object mapping paths to SHA-256 digests: {path}")
        manifest: dict[str, str] = {}
        for rel_path, digest in parsed.items():
            if not isinstance(rel_path, str) or not isinstance(digest, str):
                raise TypeError(f"JSON checksum manifest entries must map string paths to string digests: {path}")
            manifest[rel_path] = _normalize_sha256(digest, rel_path)
        return manifest

    manifest = {}
    for line_num, line in enumerate(raw_text.splitlines(), start=1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        parts = entry.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed sha256sum entry at {path}:{line_num}: {line!r}")
        digest, rel_path = parts[0], parts[1].strip()
        rel_path = rel_path.removeprefix("*")
        normalized = _normalize_sha256(digest, rel_path)
        if rel_path in manifest and not hmac.compare_digest(manifest[rel_path], normalized):
            raise ValueError(f"Conflicting SHA-256 entries for '{rel_path}' in {path}")
        manifest[rel_path] = normalized

    return manifest


def verify_model_dir_hashes(
    model_dir: str | Path,
    expected_hashes: Mapping[str, str] | str | Path,
) -> None:
    """Verify files in ``model_dir`` against expected SHA-256 digests, failing closed on any error."""
    hashes = load_checksum_manifest(expected_hashes) if isinstance(expected_hashes, (str, Path)) else expected_hashes
    if not hashes:
        raise ValueError("expected_hashes manifest must not be empty.")

    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found: {root}")

    for rel_path, expected_digest in hashes.items():
        safe_rel_path = _validate_relative_path(rel_path)
        normalized_expected = _normalize_sha256(expected_digest, rel_path)

        file_path = root / safe_rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected model file missing during SHA-256 verification: '{rel_path}' ({file_path})")

        with file_path.open("rb") as f:
            actual_digest = hashlib.file_digest(f, "sha256").hexdigest()

        if not hmac.compare_digest(actual_digest, normalized_expected):
            raise ValueError(
                f"SHA-256 checksum mismatch for '{rel_path}': expected {normalized_expected}, got {actual_digest}"
            )
