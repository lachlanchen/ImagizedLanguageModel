import math
import numpy as np
import pytest
import torch

from ilm.visual_lm import word_run_translation as word
from scripts import train_visual_word_run_translation as train


@pytest.fixture
def runtime():
    torch.manual_seed(776)
    torch.set_num_threads(1)
    blobs = [bytes(1024), bytes(range(256)) * 4, bytes([97]) * 1024]
    inv = word.glyph.Inventory(blobs, [7, 8, 9])
    runs = ((), (8,), (9, 8), (8, 9))
    cfg = word.glyph.Config(width=16, heads=2, ff=32, layers=1, max_len=64, dropout=0)
    net = word.MaskedWriter(inv, runs, max_words=4, max_gap=2, cfg=cfg)
    return word.WordRunTranslator(net, inv, runs)


def pic(rt, ids):
    return word.png(word.glyph.image_from_ink([rt.inv.blobs[i - 7] for i in ids]))


def test_lossless_native_runs_and_cap(runtime):
    rt = runtime
    for seq in ((), (7, 7), (7, 8, 9, 7, 7, 9, 8, 7), (8, 7, 9, 8), (8, 9)):
        parts = word.segment(seq, 7)
        raw, stop, n = word.draw(
            rt.inv,
            rt.indices,
            [rt.indices.index(w) for w, g in parts],
            [g for w, g in parts],
        )
        assert (raw, stop, n) == (pic(rt, seq), "eos", len(seq))
    assert word.draw(rt.inv, rt.indices, [0], [192])[1:] == ("eos", 192)
    assert word.draw(rt.inv, rt.indices, [1, 0], [192, 0])[1:] == ("cap", 192)
    assert word.draw(rt.inv, rt.indices, [2], [191])[1:] == ("cap", 192)
    assert word.draw(rt.inv, rt.indices, [1, 2], [0, 0])[1:] == ("no_eos", 3)


def test_word_features_and_masked_targets(runtime):
    rt = runtime
    assert not torch.equal(rt.model.spelling[2], rt.model.spelling[3])
    assert rt.model.spelling[0].count_nonzero() == 0
    state = rt.condition(pic(rt, [9]))
    w, g, mask = rt.empty_canvas(3)

    def hidden():
        return rt.model.slots(state, w, g, mask, torch.ones_like(mask), rt.proto)

    with torch.inference_mode():
        first = hidden()
        w[:, 1] = 2
        g[:, 1] = 1
        assert torch.equal(first, hidden())
        mask[:, 1] = False
        assert not torch.equal(first[:, 0], hidden()[:, 0])


def test_commit_order_and_one_pass(runtime):
    rt = runtime
    with torch.no_grad():
        rt.model.length.weight.zero_()
        rt.model.length.bias.zero_()
        rt.model.length.bias[4] = 10
    src = pic(rt, [8, 8])
    one = rt.generate(src, 1)
    four = rt.generate(src, 4)
    for k in ("word_ids", "gaps", "active", "confidence"):
        assert four["trace"][0][k] == one["trace"][0][k]
    visible = {}
    for i, record in enumerate(four["trace"], 1):
        before = [j for j, on in enumerate(record["active"]) if on]
        assert set(before) == set(range(5)) - visible.keys()
        keep = len(before) - ((4 - i) * 5 // 4)
        ordered = sorted(before, key=lambda j: (-record["confidence"][j], j))
        assert record["commits"] == ordered[:keep]
        for j, expected in visible.items():
            assert (
                record["word_ids"][j],
                record["gaps"][j],
                record["confidence"][j],
            ) == expected
        visible.update(
            (j, (record["word_ids"][j], record["gaps"][j], record["confidence"][j]))
            for j in record["commits"]
        )
    assert len(visible) == 5


def test_supported_and_collapsed_candidate_scores(runtime):
    rt = runtime
    src = pic(rt, [8])
    scored = rt.score_target(src, pic(rt, [7, 8, 7]))
    assert (
        scored["words"] == 1
        and scored["events"] == 5
        and scored["strict_score"] == scored["score"]
    )
    unknown = rt.score_target(src, pic(rt, [7, 7, 7, 9]))
    assert unknown["unknown_positions"] == [0] and unknown[
        "gap_overflow_positions"
    ] == [0]
    assert (
        not unknown["fully_addressed"]
        and math.isfinite(unknown["score"])
        and unknown["strict_score"] == -math.inf
    )
    overflow = rt.score_target(src, pic(rt, [8, 7] * 5))
    assert (
        not overflow["length_supported"]
        and overflow["unknown_positions"] == []
        and math.isfinite(overflow["score"])
    )
    assert rt.score_target(src, pic(rt, []))["words"] == 0


def test_masked_training_objectives(runtime):
    model = runtime.model.train()
    src = torch.tensor([[8, 9], [9, 0]])
    ws = torch.tensor([[1, 3, 0], [2, 0, 0]])
    gs = torch.tensor([[0, 1, 0], [0, 0, 0]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    arr = train.masks(np.array([3, 2]), 1)
    assert (
        not arr[1, 2]
        and np.all(arr.sum(1) > 0)
        and np.array_equal(arr, train.masks(np.array([3, 2]), 1))
    )
    loss, terms = train.losses(
        model, src, ws, gs, torch.tensor(arr), valid, torch.tensor([1.0, 0.5])
    )
    assert (terms > 0).all()
    loss.backward()
    assert (
        model.prototype.grad.abs().sum() > 0 and model.spell.weight.grad.abs().sum() > 0
    )
    assert model.reader.layers[0].linear1.weight.grad.abs().sum() > 0


def test_permuted_features_restore_only_the_wrong_word_rows(runtime):
    inv, runs = runtime.inv, runtime.indices
    expected = word.features(inv, runs)
    donors = word.donors(len(runs), "permuted")
    assert sorted(donors) == list(range(len(runs))) and donors[0] == 0
    assert all(i != j for i, j in enumerate(donors) if i)
    torch.manual_seed(104)
    genuine = word.MaskedWriter(inv, runs, 4, 2, runtime.model.cfg)
    torch.manual_seed(104)
    other = word.MaskedWriter(inv, runs, 4, 2, runtime.model.cfg, assignment="permuted")
    assert torch.equal(other.spelling, expected[donors])
    assert torch.equal(genuine.spelling, expected)
    assert all(
        torch.equal(x, y)
        for x, y in zip(genuine.parameters(), other.parameters(), strict=True)
    )
