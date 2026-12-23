from hashlib import sha256
import json

from demo.contract import ROOT


def test_portable_export_matches_available_inputs():
    bundle = json.loads((ROOT / "demo/web/assets/demo.v1.json").read_text(encoding="utf-8"))
    checked = 0
    for source in bundle["provenance"]["sources"]:
        path = ROOT / source["path"]
        assert path.is_relative_to(ROOT)
        if path.is_file():
            assert sha256(path.read_bytes()).hexdigest() == source["sha256"]
            checked += 1
    assert checked >= 135
