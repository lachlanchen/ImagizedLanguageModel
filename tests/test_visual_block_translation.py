import numpy as np
import pytest
import torch

from ilm.visual_lm import ordered_block_translation as b
from scripts import train_visual_block_translation as fit


@pytest.fixture
def runtime():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    blobs = [bytes(1024), bytes(range(256)) * 4]
    inv = b.glyph.Inventory(blobs, [7, 8])
    cfg = b.glyph.Config(width=16, heads=2, layers=1, ff=32, dropout=0, max_len=32)
    return b.BlockTranslator(b.EnglishCodec(3), b.Predictor(inv, cfg), inv)


def force(events, rt):
    with torch.no_grad():
        last = rt.codec.motor[-1]
        last.weight.zero_()
        bias = last.bias.view(4, -1)
        bias.zero_()
        for pos, k in enumerate(events):
            bias[pos, k] = 10


def test_joint_encoder_and_canonical_eos(runtime):
    rt = runtime
    idx = torch.tensor([1, 2, 1, 2])
    original = rt.codec.codes(rt.features, idx)
    for j in range(4):
        other = idx.clone()
        other[j] = 0
        assert torch.all(rt.codec.codes(rt.features, other) != original)
    raw = b.optical_inputs(rt.blobs, "cpu")
    assert len(torch.unique(raw, dim=0)) == 4
    assert b.canonical_events(
        torch.tensor([[1, 0, 2, 0], [0, 0, 2, 2]]), 3
    ).tolist() == [[1, 0, 3, 3], [0, 3, 3, 3]]


def test_generate_uses_recoded_emission_not_raw_proposal(runtime):
    rt = runtime
    force([1, 2, 1, 2], rt)
    source = rt.render(rt.labels[1:2])
    output = rt.generate(source)
    assert (
        output["length"],
        output["stop"],
        len(output["blocks"]),
        len(output["choices"]),
    ) == (192, "cap", 49, 193)
    diag = rt.diagnose(source, output["png"])
    assert np.array_equal(diag["predicted_blocks"], output["blocks"])
    assert np.array_equal(diag["predicted_logits"], diag["local_gold_prefix_logits"])
    assert not np.array_equal(diag["gold_blocks"][0], output["blocks"][0])
    assert diag["target_indices"][-1].tolist() == [0, -1, -1, -1]


def test_oracle_unknown_empty_and_extra_cells(runtime):
    rt = runtime
    force([2, 1, 2, 1], rt)
    raw = b.png(b.glyph.image_from_ink([bytes([57]) * 1024]))
    result = rt.reconstruct(raw)
    assert result["unknown_positions"] == [0] and not result["admissible"]
    assert result["target_indices"].tolist() == [[-2, 0, -1, -1]]
    assert (result["stop"], result["length"]) == ("no_eos", 4)
    empty = rt.reconstruct(rt.render([]))
    assert empty["target_indices"].tolist() == [[0, -1, -1, -1]]
    assert not np.array_equal(result["gold_blocks"], empty["gold_blocks"])
    force([0] * 4, rt)
    out = rt.generate(raw)
    assert (out["length"], out["stop"], out["png"]) == (0, "eos", rt.render([]))


def test_censor_preserves_whole_target(runtime):
    rt = runtime
    src = rt.render(rt.labels[1:2])
    long = rt.render([rt.labels[2]] * 200)
    d = rt.diagnose(src, long)
    assert not d["admissible"] and d["length_censored"] and d["unknown_positions"] == []
    assert d["valid"].sum() == 201 and len(d["gold_blocks"]) == 51
    assert d["predicted_valid"].sum() == 49
    assert np.isnan(d["predicted_logits"][49:]).all()


def test_motor_grad_and_history_mask(runtime):
    rt = runtime
    rt.codec.requires_grad_(False)
    prediction = torch.zeros(2, 3, 64, requires_grad=True)
    t = torch.tensor(
        [[[1, 0, 3, 3], [3] * 4, [3] * 4], [[2] * 4, [1] * 4, [0, 3, 3, 3]]]
    )
    nll, ce, valid = fit.errors(rt.codec.logits(prediction), t, 3)
    nll.sum().backward()
    assert prediction.grad.abs().sum() > 0 and not any(
        p.grad is not None for p in rt.codec.parameters()
    )
    assert ce[~valid].sum() == 0
    assert not fit.exchange_mask(valid, 5)[0].any()
    assert fit.schedule(67, "predictor")[:2] == fit.schedule(67, "predictor")[:2]
    for i in range(0, 16, 2):
        schedule = fit.schedule(67, "predictor")
        assert sorted(schedule[i] + schedule[i + 1]) == list(range(67))
