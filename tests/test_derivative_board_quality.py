import pytest

from scripts.score_derivative_board_energy import account


@pytest.fixture
def panel():
    rows, replay = [], []
    for i in range(48):
        address = dict(
            id=str(i), source=f"source-{i}", split="dev" if i < 24 else "test"
        )
        rows.append(
            dict(
                address,
                group=str(i),
                masked_png="image",
                masked_stop="eos",
                primary=dict(masked=i % 2 == 0, qwen=i % 4 == 0),
                secondary=dict(masked=False, qwen=i == 0),
            )
        )
        replay.append(
            dict(address, png="image", stop="eos", parity={"score_transfer": True})
        )
    gpu = dict(
        physical_uuid="A",
        completed=True,
        completed_cases=48,
        all_scores_transfer=True,
        missing_ids=[],
        mismatch_ids=[],
        total_board=dict(device="A", joules=120),
    )
    other = dict(device="A", joules=240, server_context_completed=True)
    return rows, replay, gpu, other


def test_total_board_energy_includes_misses_and_preserves_both_readers(panel):
    result = account(*panel)
    p = result["reviewers"]["primary"]
    assert (p["native_whole"], p["qwen_whole"]) == (24, 12)
    assert (p["native_joules_per_whole"], p["qwen_joules_per_whole"]) == (5, 20)
    assert p["qwen_over_native_joules_per_whole"] == 4
    s = result["reviewers"]["secondary"]
    assert s["native_whole"] == 0 and s["native_joules_per_whole"] is None
    assert (
        s["qwen_joules_per_whole"] == 240
        and s["qwen_over_native_joules_per_whole"] is None
    )


@pytest.mark.parametrize("changed", [dict(stop="no_eos"), dict(png="different")])
def test_changed_output_requires_its_own_grade(panel, changed):
    rows, replay, gpu, other = panel
    replay[0].update(changed)
    with pytest.raises(ValueError, match="Inconsistent grade transfer"):
        account(*panel)
    replay[0]["parity"]["score_transfer"] = False
    gpu.update(mismatch_ids=["0"], all_scores_transfer=False)
    result = account(*panel)
    p = result["reviewers"]["primary"]
    assert result["exact_gpu_transfers"] == 47
    assert p["splits"]["dev"]["transferred_native_whole"] == 11
    assert p["splits"]["test"]["transferred_native_whole"] == 12
    assert p["native_whole"] is None and p["native_joules_per_whole"] is None
    assert (
        p["qwen_over_native_joules_per_whole"] is None
        and p["qwen_joules_per_whole"] == 20
    )


def test_partial_session_includes_missing_cases(panel):
    rows, replay, gpu, other = panel
    replay.pop()
    gpu.update(
        completed=False,
        completed_cases=47,
        missing_ids=["47"],
        all_scores_transfer=False,
    )
    result = account(*panel)
    assert result["native_board_joules"] is None
    assert result["reviewers"]["primary"]["qwen_whole"] == 12
    assert result["missing_ids"] == ["47"]
    replay.reverse()
    with pytest.raises(ValueError, match="Different GPU recipient"):
        account(*panel)


@pytest.mark.parametrize(
    ("changes", "qwen_cost"),
    [
        (dict(joules=None), None),
        (dict(joules=0), 0),
        (dict(server_context_completed=False), None),
        (dict(device="B"), 20),
        (dict(joules=-1), None),
    ],
)
def test_unavailable_or_incomparable_energy(panel, changes, qwen_cost):
    rows, replay, gpu, other = panel
    other.update(changes)
    result = account(*panel)["reviewers"]["primary"]
    assert result["native_joules_per_whole"] == 5
    assert result["qwen_joules_per_whole"] == qwen_cost
    assert result["qwen_over_native_joules_per_whole"] is None
