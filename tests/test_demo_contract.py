import copy
import json

import pytest

from demo.contract import ROOT, encode


@pytest.fixture
def bundle():
    return json.loads((ROOT / "demo/web/assets/demo.v1.json").read_text(encoding="utf-8"))


def test_roundtrip(bundle):
    assert json.loads(encode(bundle)) == bundle


@pytest.mark.parametrize(("field", "value"), [("n", -1), ("meanPct", float("nan")), ("sourceIds", ["unknown"] * 5)])
def test_reject_invalid_benchmark(bundle, field, value):
    bad = copy.deepcopy(bundle)
    bad["benchmark"][0][field] = value
    with pytest.raises(ValueError):
        encode(bad)
