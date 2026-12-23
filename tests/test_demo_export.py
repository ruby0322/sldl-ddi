from hashlib import sha256
import json

from demo.contract import ROOT


TEXT_SUFFIXES = {".csv", ".ipynb", ".json"}


def _digests(path):
    """SHA-256 of the file; for text, of its LF and CRLF forms, since git may check out either."""
    raw = path.read_bytes()
    if path.suffix not in TEXT_SUFFIXES:
        return {sha256(raw).hexdigest()}
    lf = raw.replace(b"\r\n", b"\n")
    return {sha256(data).hexdigest() for data in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def test_portable_export_matches_available_inputs():
    bundle = json.loads((ROOT / "demo/web/assets/demo.v1.json").read_text(encoding="utf-8"))
    checked = 0
    for source in bundle["provenance"]["sources"]:
        path = ROOT / source["path"]
        assert path.is_relative_to(ROOT)
        if path.is_file():
            assert source["sha256"] in _digests(path), source["path"]
            checked += 1
    assert checked >= 135
