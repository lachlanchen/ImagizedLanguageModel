"""Match differentiable surface scores to a brute-force address enumeration."""

from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import load_model, save_model

from ilm.visual_lm.context_span_writer import SpanWriter
from ilm.visual_lm.standalone_sentence import Page, ink_key


def sample():
    ink = {}
    for i in range(2):
        tile = np.zeros((32, 32), dtype=np.uint8)
        tile[i, 5:10] = 160 + i
        key = ink_key(tile.tobytes())
        ink[key] = tile.tobytes()
    a, b = ink
    return Page((a,), (), (b,), (a, b), (a,)), ink


def test_exact_likelihood_and_all_trainable_gradients_match_enumeration():
    torch.manual_seed(4)
    page, palette = sample()
    model = SpanWriter.from_parent()
    p = model.prepare(page, palette)
    g, d, c = model.log_tables(p)
    mass = defaultdict(list)
    mass[page.sentence].append(g[0].exp())
    for i in range(len(p.paths.removals)):
        for j in range(len(p.paths.insertions)):
            y = p.paths.paint(i, j)
            mass[y].append((g[1:] + d[:, i] + c[:, j]).exp().sum())
    probs = {y: torch.stack(routes).sum() for y, routes in mass.items()}
    torch.testing.assert_close(
        torch.stack(list(probs.values())).sum(), torch.tensor(1.0)
    )
    targets = [page.sentence, (page.title[0],)]
    params = list(model.parameters())
    brute = -torch.stack([probs[t] for t in targets]).sum().log()
    exact = model.loss(p, targets)
    torch.testing.assert_close(exact, brute)
    for a, b in zip(
        torch.autograd.grad(exact, params),
        torch.autograd.grad(brute, params),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    assert model.loss(p, [("absent",)]) is None
    answer, candidates = model.write(p)
    expected = max(candidates, key=lambda y: float(probs[y].detach()))
    assert answer == expected


def test_complete_checkpoint_replay_without_parent(tmp_path):
    torch.manual_seed(7)
    page, ink = sample()
    net = SpanWriter.from_parent()
    original = net.write(net.prepare(page, ink))
    dest = tmp_path / "model.safetensors"
    save_model(net, str(dest))
    restored = SpanWriter()
    load_model(restored, str(dest))
    assert restored.write(restored.prepare(page, ink)) == original


def test_scoring_boundaries_address_same_physical_regions_as_motor():
    from ilm.visual_lm.context_span_writer import FIELDS

    page, palette = sample()
    net = SpanWriter.from_parent()
    prepared = net.prepare(page, palette)
    offsets = {}
    cursor = 0
    for name in FIELDS:
        offsets[name] = cursor
        cursor += len(getattr(page, name)) + 1
    left, right = prepared.removals
    for i, (a, b) in enumerate(prepared.paths.removals):
        assert (int(left[i]), int(right[i])) == (
            offsets["sentence"] + a,
            offsets["sentence"] + b,
        )
    left, right = prepared.insertions
    assert prepared.paths.insertions[0] == (None, 0, 0)
    for i, (f, a, b) in enumerate(prepared.paths.insertions[1:]):
        assert (int(left[i]), int(right[i])) == (offsets[f] + a, offsets[f] + b)
