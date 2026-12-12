"""Offline contracts for public Mercury fixture metadata (no network)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

MANIFEST = Path(__file__).resolve().parents[2] / "data" / "mryx" / "public_manifest.json"
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def _fixture_paths():
    paths_file = MANIFEST.parent / "fixture_paths.py"
    spec = importlib.util.spec_from_file_location("mryx_fixture_paths", paths_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _derive_module():
    derive_file = MANIFEST.parent / "derive_fixture.py"
    spec = importlib.util.spec_from_file_location("mryx_derive_fixture", derive_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_mryx_manifest_lists_bundled_fixtures_with_hashes():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["schema"] == "molcrys-kit.mryx-public-fixtures.v2"
    fixtures = data["fixtures"]
    assert fixtures, "at least one public fixture entry is required"
    for entry in fixtures:
        assert _SHA256.match(entry["derived_sha256"])
        assert entry["bundled_path"]
        upstream = entry["upstream"]
        assert _SHA256.match(upstream["sha256"])
        assert upstream["source_url"].startswith("https://")
        assert upstream["license"]
        assert entry["anonymization"]["byte_identical_to_upstream"] is False
        derivation = entry["derivation"]
        assert derivation["algorithm"] == "stable_gzip_compress"
        assert derivation["gzip_mtime"] == 0
        assert derivation["gzip_xfl"] == 2
        assert derivation["gzip_os"] == 255
        assert derivation["deflate_wbits"] == -15
        assert derivation["gzip_compresslevel"] == 9
        assert "Not stdlib gzip.compress" in derivation["python_contract"]
        tier = entry["tier_a_expectations"]
        assert tier["n_atoms"] > 0
        assert len(tier["cellpar_deg"]) == 6
        assert tier["structure_label"] == entry["anonymization"]["replaces_structure_label"]


def test_public_mryx_manifest_documents_blocked_sources():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    blocked = data.get("investigated_but_blocked", [])
    assert blocked, "record publishers or hosts that blocked automated download"
    for item in blocked:
        assert item.get("blocker")


@pytest.mark.parametrize(
    "entry",
    json.loads(MANIFEST.read_text(encoding="utf-8"))["fixtures"],
    ids=lambda item: item["id"],
)
def test_bundled_fixture_present_and_matches_derived_sha256(entry):
    path = _fixture_paths().resolve_bundled_fixture(entry)
    assert path.is_file()
    assert path.stat().st_size > 0


def test_resolve_bundled_fixture_fails_closed_on_checksum_mismatch():
    entry = json.loads(MANIFEST.read_text(encoding="utf-8"))["fixtures"][0]
    _fixture_paths().resolve_bundled_fixture(entry)
    with pytest.raises(ValueError, match="derived sha256 mismatch"):
        _fixture_paths().resolve_bundled_fixture({**entry, "derived_sha256": "0" * 64})


def test_stable_gzip_portable_header_bytes():
    import struct

    derive = _derive_module()
    payload = b"portable-gzip-header-contract"
    blob = derive.stable_gzip_compress(payload)
    assert blob[:2] == b"\x1f\x8b"
    assert blob[2] == 8
    assert blob[3] == 0
    assert struct.unpack("<I", blob[4:8])[0] == 0
    assert blob[8] == 2
    assert blob[9] == 255


def test_stable_gzip_derivation_is_independent_of_wall_clock(monkeypatch):
    derive = _derive_module()
    payload = b"<?xml version='1.0'?><All><label>mck_tier_a_triclinic_anon</label></All>"
    monkeypatch.setattr("time.time", lambda: 1_000_000.0)
    first = derive.stable_gzip_compress(payload)
    monkeypatch.setattr("time.time", lambda: 9_999_999_999.0)
    second = derive.stable_gzip_compress(payload)
    assert first == second


# Deflate streams are not unique: zlib, zlib-ng and other builds may emit
# different (equally valid) level-9 bytes for the same payload.  Across
# builds the contract is therefore the gzip header fields, the trailer
# (CRC-32 and size of the payload, both build independent), the decompressed
# payload and what the reader makes of it.  Byte identity of the deflate
# body is asserted only within one process, where the zlib build is fixed.
# The manifest pins the committed file through derived_sha256 (checked by
# resolve_bundled_fixture); it records no separate payload digest.
_GZIP_HEADER_LEN = 10
_GZIP_TRAILER_LEN = 8


def _read_mryx(path):
    import warnings

    from molcrys_kit.io import read_mryx_atoms

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return read_mryx_atoms(path)


def test_bundled_fixture_matches_deterministic_gzip_payload(tmp_path):
    import gzip

    import numpy as np

    derive = _derive_module()
    entry = json.loads(MANIFEST.read_text(encoding="utf-8"))["fixtures"][0]
    # Fails closed unless the committed bytes match the manifest derived_sha256.
    bundled_path = _fixture_paths().resolve_bundled_fixture(entry)
    bundled = bundled_path.read_bytes()
    payload = gzip.decompress(bundled)

    recompressed = derive.stable_gzip_compress(payload)
    # Same process, same zlib build: the derivation is byte-deterministic.
    assert derive.stable_gzip_compress(payload) == recompressed

    assert recompressed[:_GZIP_HEADER_LEN] == bundled[:_GZIP_HEADER_LEN]
    assert recompressed[-_GZIP_TRAILER_LEN:] == bundled[-_GZIP_TRAILER_LEN:]
    assert gzip.decompress(recompressed) == payload

    rewritten = tmp_path / "recompressed.mryx"
    rewritten.write_bytes(recompressed)
    got, want = _read_mryx(rewritten), _read_mryx(bundled_path)
    tier = entry["tier_a_expectations"]
    assert len(got) == len(want) == tier["n_atoms"]
    assert got.get_chemical_symbols() == want.get_chemical_symbols()
    np.testing.assert_array_equal(got.get_positions(), want.get_positions())
    np.testing.assert_array_equal(np.asarray(got.cell), np.asarray(want.cell))
    assert got.info["mryx"].get("label") == tier["structure_label"]


def test_anonymize_upstream_twice_yields_identical_bytes(monkeypatch, tmp_path):
    import gzip

    import numpy as np

    derive = _derive_module()
    entry = json.loads(MANIFEST.read_text(encoding="utf-8"))["fixtures"][0]
    bundled_path = _fixture_paths().resolve_bundled_fixture(entry)
    bundled = bundled_path.read_bytes()
    # Round-trip: bundled → replace label back → anonymize again → same payload.
    xml = gzip.decompress(bundled).decode("utf-8")
    anon = entry["anonymization"]["replaces_structure_label"]
    raw = entry["anonymization"]["removed_identifiers"][0]
    restored = xml.replace(anon, raw)
    upstream_like = derive.stable_gzip_compress(restored.encode("utf-8"))
    monkeypatch.setattr("time.time", lambda: 100.0)
    first = derive.anonymize_upstream_bytes(upstream_like, raw, anon)
    monkeypatch.setattr("time.time", lambda: 9_999_999_999.0)
    second = derive.anonymize_upstream_bytes(upstream_like, raw, anon)
    # Same process: byte-identical regardless of wall clock.
    assert first == second

    # Across zlib builds: same header fields, trailer and decompressed payload;
    # anonymization replaced the label and nothing else.
    assert first[:_GZIP_HEADER_LEN] == bundled[:_GZIP_HEADER_LEN]
    assert first[-_GZIP_TRAILER_LEN:] == bundled[-_GZIP_TRAILER_LEN:]
    assert gzip.decompress(first) == gzip.decompress(bundled)

    rewritten = tmp_path / "reanonymized.mryx"
    rewritten.write_bytes(first)
    got, want = _read_mryx(rewritten), _read_mryx(bundled_path)
    assert got.get_chemical_symbols() == want.get_chemical_symbols()
    np.testing.assert_array_equal(got.get_positions(), want.get_positions())
    assert got.info["mryx"].get("label") == anon


@pytest.mark.parametrize(
    "entry",
    json.loads(MANIFEST.read_text(encoding="utf-8"))["fixtures"],
    ids=lambda item: item["id"],
)
def test_bundled_fixture_anonymization_preserves_site_count(entry):
    import warnings

    from molcrys_kit.io import read_mryx_atoms

    path = _fixture_paths().resolve_bundled_fixture(entry)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        atoms = read_mryx_atoms(path)
    tier = entry["tier_a_expectations"]
    assert len(atoms) == tier["n_atoms"]
    assert atoms.info["mryx"].get("label") == tier["structure_label"]