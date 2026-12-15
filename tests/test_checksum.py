from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from liquid_audio.checksum import load_checksum_manifest, verify_model_dir_hashes


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_verify_model_dir_hashes_mapping_success(tmp_path: Path) -> None:
    cfg = b'{"model_type": "lfm2"}'
    weights = b"fake-safetensors-payload"
    (tmp_path / "config.json").write_bytes(cfg)
    nested = tmp_path / "audio_detokenizer"
    nested.mkdir()
    (nested / "model.safetensors").write_bytes(weights)

    verify_model_dir_hashes(
        tmp_path,
        {
            "config.json": _sha256_bytes(cfg).upper(),
            "audio_detokenizer/model.safetensors": f"sha256:{_sha256_bytes(weights)}",
        },
    )


def test_verify_model_dir_hashes_json_manifest(tmp_path: Path) -> None:
    payload = b"hello world"
    (tmp_path / "config.json").write_bytes(payload)
    manifest = tmp_path / "checksums.json"
    manifest.write_text(json.dumps({"config.json": _sha256_bytes(payload)}), encoding="utf-8")

    verify_model_dir_hashes(tmp_path, manifest)


def test_verify_model_dir_hashes_sha256sum_manifest(tmp_path: Path) -> None:
    a = b"file-a"
    b = b"file-b"
    (tmp_path / "a.bin").write_bytes(a)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b)

    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text(
        f"# comment line\n\n{_sha256_bytes(a)}  a.bin\n{_sha256_bytes(b)} *sub/b.bin\n",
        encoding="utf-8",
    )

    loaded = load_checksum_manifest(manifest)
    assert loaded == {"a.bin": _sha256_bytes(a), "sub/b.bin": _sha256_bytes(b)}
    verify_model_dir_hashes(tmp_path, manifest)


def test_verify_model_dir_hashes_mismatch_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_bytes(b"actual-content")
    wrong_hash = _sha256_bytes(b"expected-content")

    with pytest.raises(ValueError, match=r"SHA-256 checksum mismatch for 'config\.json'"):
        verify_model_dir_hashes(tmp_path, {"config.json": wrong_hash})


def test_verify_model_dir_hashes_missing_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Expected model file missing"):
        verify_model_dir_hashes(tmp_path, {"missing.safetensors": "0" * 64})


def test_verify_model_dir_hashes_empty_manifest_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        verify_model_dir_hashes(tmp_path, {})

    empty_manifest = tmp_path / "empty.txt"
    empty_manifest.write_text("# only comments\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not be empty"):
        verify_model_dir_hashes(tmp_path, empty_manifest)


@pytest.mark.parametrize("bad_path", ["", ".", "../escape.bin", "sub/../../escape.bin", "/etc/passwd"])
def test_verify_model_dir_hashes_rejects_invalid_paths(tmp_path: Path, bad_path: str) -> None:
    with pytest.raises(ValueError, match=r"relative path|Invalid manifest path"):
        verify_model_dir_hashes(tmp_path, {bad_path: "a" * 64})


@pytest.mark.parametrize("bad_digest", ["", "not-hex", "a" * 63, "g" * 64])
def test_verify_model_dir_hashes_rejects_invalid_digest(tmp_path: Path, bad_digest: str) -> None:
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
        verify_model_dir_hashes(tmp_path, {"config.json": bad_digest})


def test_load_checksum_manifest_rejects_malformed_and_conflicting_entries(tmp_path: Path) -> None:
    malformed = tmp_path / "bad.txt"
    malformed.write_text("not_two_columns\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed sha256sum entry"):
        load_checksum_manifest(malformed)

    conflicting = tmp_path / "conflict.txt"
    conflicting.write_text(f"{'a' * 64}  config.json\n{'b' * 64}  config.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting SHA-256 entries"):
        load_checksum_manifest(conflicting)


def test_verify_model_dir_hashes_follows_hf_cache_style_symlinks(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob_file = blobs / "blob123"
    payload = b"hub-blob-content"
    blob_file.write_bytes(payload)

    snapshot = tmp_path / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    link = snapshot / "config.json"
    try:
        link.symlink_to(blob_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    verify_model_dir_hashes(snapshot, {"config.json": _sha256_bytes(payload)})
