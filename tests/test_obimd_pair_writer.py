"""CPU checks of the native OBIMD motor, pair laws, and training exposure."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from ilm.visual_lm import obimd_pair_writer as g
from scripts.etym import obimd_gap_data as data
from scripts.train_obimd_pair import Bank, schedule


def crop(n):
    x = np.zeros(4096, dtype="u1")
    x[8 + n : 22 + n] = 1
    return np.packbits(x).tobytes()


def test_native_motor_and_protected_mask():
    cells = [crop(i) for i in range(6)] + [None]
    source = data.pixels(cells, 2)
    assert g.decode_strip(source, 2) == cells[:2] + [None, None] + cells[4:]
    for start in (1, 3):
        with pytest.raises(ValueError, match="Mask"):
            g.decode_strip(source, start)
    assert source == data.pixels(cells[:2] + [crop(101), crop(203)] + cells[4:], 2)
    assert g.mosaic([cells[1], cells[3]]) == data.reply((cells[1], cells[3]))


def test_chunked_joint_and_marginal_ties():
    logits = torch.zeros(9)
    ab = torch.zeros(9, 16)
    chunks = list(g.learned_blocks(logits, logits, ab, ab, chunk_size=2))
    joint = np.vstack([b for _, b in chunks])
    assert joint.sum() == pytest.approx(1)
    summary = g.summarize(chunks, list("abcdefghi"))
    assert [r["labels"] for r in summary["top_pairs"]] == [["a", c] for c in "abcde"]
    assert summary["topk"] == [list("abcde"), list("abcde")]
    first = torch.tensor([0.55, 0.45]).log()
    compat = torch.eye(2)
    second = torch.tensor([[0.0, 0.0], [100.0, -100.0]]).T
    ranked = g.summarize(
        g.learned_blocks(first, torch.zeros(2), compat, second), ["a", "b"]
    )
    assert ranked["labels"] == ["b", "a"] and ranked["topk"][0][0] == "a"


def test_count_paths_match_exhaustive_reconstruction(tmp_path):
    counts = g.Counts(69)
    for ids in (
        [0, 1, 1, 2, 3, 4],
        [1, 2, 3, 2, 60, 4],
        [0, 1, -1, 2, 3, 65],
        [66, 0, 1, 2, 66, 1],
    ):
        counts.observe(ids)
    inputs = [0, 1, None, None, 3, 2]
    file = tmp_path / "c.gz"
    counts.save(file)
    loaded = g.Counts.load(file)
    forward, reverse = (0, 1), (2, 3)
    expected = np.zeros((69, 69))
    for a in range(69):
        for b in range(69):
            expected[a, b] = (
                counts.backoff(forward, 0)[a]
                * counts.backoff(forward + (a,), 0)[b]
                * counts.backoff(reverse, 1)[b]
                * counts.backoff(reverse + (b,), 1)[a]
            )
    for mode in g.MODES[1:]:
        joint = np.vstack([b for _, b in loaded.joint_chunks(mode, inputs, 2)])
        assert (joint > 0).all()
        if mode == "optical_count":
            np.testing.assert_allclose(joint, expected)
        else:
            assert joint.sum() == pytest.approx(1)
            assert loaded.pairs[-1].get((1, 2)) == 3


def test_rotation_and_target_exclusion():
    labels = list("abcdef")
    bits = [crop(i) for i in range(6)]
    group = SimpleNamespace(id="g", bits=bits, labels=labels, mask_start=2)
    bank = Bank([group], dict(zip(labels, bits)), "cpu")
    assert bank.rows[0][2] == [2, 3, 1]
    net = g.SignModel(len(labels))
    torch.set_num_threads(1)
    for ep, start in enumerate([2, 3, 1]):
        args, picked = bank.example([0], ep)
        indices, bins, targets, visible = args
        assert picked == [start] and targets.tolist() == [[start, start + 1]]
        assert not (indices == start).any() and not (indices == start + 1).any()
        assert (indices == g.HOLE).sum() == 2 and (indices == g.PAD).sum() == 28
        p, aux = net.losses(bank.tiles, *args)
        (p + 0.5 * aux).backward()
        assert (
            torch.isfinite(p)
            and net.a.weight.grad is not None
            and net.eye[1].weight.grad is not None
        )
    for e in range(8):
        assert sorted(
            i for epoch, batch in schedule(67) if epoch == e for i in batch
        ) == list(range(67))
