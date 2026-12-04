import pytest

from scripts.score_shuowen_physical_escape import decision, recurrent


def test_border_neighbors_modulo_and_median():
    ink = bytearray(1024)
    ink[0:4] = [240, 16, 80, 242]
    ink[31] = 99
    ink[32:36] = [50, 22, 33, 4]
    values = list(recurrent(bytes(ink)))
    assert len(values) == 1023
    # No diagonal/above at (0,1); above, but no left or diagonal, at (1,0).
    assert values[0] == ((3 * 4) * 4 + 3, 32)
    assert values[31] == ((0 * 4 + 3) * 4 + 3, 66)
    assert values[32][1] == 6
    # MED selects above at (1,2); true=33 and predictor=80.
    assert values[33][1] == 209
    with pytest.raises(ValueError):
        list(recurrent(b""))


def test_source_independent_target_cost_cancels_in_assignment():
    costs = [4.0, 13.0, 7.0, 10.0]
    adjusted = [costs[0] + 100, costs[1] + 400, costs[2] + 100, costs[3] + 400]
    assert decision(costs) == decision(adjusted) == {"margin": 6.0, "credit": 1.0}
    assert decision([1, 1, 1, 1])["credit"] == 0.5
