import pytest
import torch

from demo.case_export import export_cases, find_row
from demo.contract import FINGERPRINT, ROOT, RUN, Sources


def test_find_row_keeps_original_order_and_accepts_reverse_orientation():
    pairs = torch.tensor([[0, 1], [4, 2], [5, 3]])
    assert find_row(pairs, [2, 4], "edge") == 1
    assert find_row(pairs, [3, 4], None) is None
    with pytest.raises(ValueError):
        find_row(pairs, [2, 4], None)
    with pytest.raises(ValueError):
        find_row(torch.cat([pairs, pairs]), [2, 4], "edge")


@pytest.mark.data
def test_fixed_cases_match_real_saved_run():
    path = ROOT / "demo/quick_runs" / RUN
    if not path.exists():
        pytest.skip("Local Demo v2 Quick run is unavailable")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    fingerprint, dataset, graph, pairs, quick = export_cases(ROOT / "data", path, Sources())
    assert fingerprint == FINGERPRINT
    assert dataset["splitCounts"]["valid"]["neg"] == 101882
    assert {frozenset(edge) for edge in graph["trainEdges"]} == {
        frozenset(edge) for edge in ["AX", "AY", "BX", "BY", "CX", "CY", "BD"]
    }
    assert [p["row"] for p in pairs.values()] == [2130, 16085, 1997]
    ab, ac, ae = (pairs[key]["scores"] for key in ("AB", "AC", "AE"))
    assert ab["adamic_adar"] == ac["adamic_adar"] > ae["adamic_adar"]
    assert ae["node2vec"] > ab["node2vec"] > ac["node2vec"]
    assert ab["graphsage"] > ac["graphsage"] > ae["graphsage"]
    assert all(ab[row["method"]] < row["threshold20"] for row in quick["methods"])
