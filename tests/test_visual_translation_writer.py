from collections import Counter
import math
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm import translation_writer as writer
from scripts import train_visual_translation_writer as fit
from scripts import write_visual_usage as native


def test_donor_indices_and_eight_complete_sweeps():
    rows = [
        SimpleNamespace(domain=d, weight=w)
        for d, w in (("a", 1), ("b", 1), ("a", 1), ("b", 1), ("a", 0.5))
    ]
    donors = fit.donors(rows)
    assert sorted(donors) == list(range(5)) and donors[-1] == 4
    assert all(
        (rows[d].domain, rows[d].weight) == (r.domain, r.weight)
        for r, d in zip(rows, donors)
    )
    batches = fit.schedule(135)
    assert len(batches) == 24
    for i in range(0, len(batches), 3):
        assert list(map(len, batches[i : i + 3])) == [64, 64, 7]
        assert Counter(j for b in batches[i : i + 3] for j in b) == Counter(range(135))


def test_weighted_multi_positive_loss_and_gradient():
    vector = F.normalize(
        torch.tensor([[2.0, 1.0], [2.0, 3.0], [1.0, 4.0]], requires_grad=True), dim=1
    )
    assignment = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([4, 4, 5])
    weights = torch.tensor([0.5, 1.0, 1.0])
    nll = torch.tensor([1.0, 2.0, 3.0])
    loss, terms, _ = fit.objectives(vector, assignment, labels, weights, nll)
    logits = (vector.detach().numpy() @ assignment.numpy().T) / 0.07
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    expected = np.average(
        [-math.log(p[i, labels.numpy() == j].sum()) for i, j in enumerate(labels)],
        weights=weights,
    )
    assert np.isclose(terms[2].item(), expected)
    assert np.isclose(loss.item(), terms[0].item() + terms[1].item() + 0.25 * expected)
    assert torch.isfinite(torch.autograd.grad(loss, vector)[0]).all()


def test_native_state_and_stopping(tmp_path, monkeypatch):
    known = bytes([15]) * 1024
    novel = bytes([125]) * 1024
    inv = motor.Inventory([known], [motor.OFFSET])
    cfg = motor.Config(width=8, heads=2, ff=16, layers=1, dropout=0, max_len=16)
    net = writer.AlignmentWriter(inv, cfg).eval()
    model = writer.Translator(net, inv)
    image = native.png(motor.image_from_ink([novel]))
    state = model.condition(image)
    assert model.labels == (None, motor.key(known))
    assert (
        state.vector.shape == (1024,) and abs(np.linalg.norm(state.vector) - 1) < 2e-6
    )
    probs, escape = model.next_probabilities(state, ())
    assert np.isclose(probs.sum() + escape, 1) and len(model.next_logits(state)) == 2
    monkeypatch.setattr(writer, "LIMIT", 2)
    monkeypatch.setattr(model, "_next", lambda s, ids: torch.tensor([0, 2]))
    raw, stop, length = model.free(state)
    assert (stop, length) == ("cap", 2) and native.native(raw)[0] == (
        motor.key(known),
    ) * 2
    monkeypatch.setattr(
        model, "_next", lambda s, ids: torch.tensor([int(len(ids) == 2) * 3, 2])
    )
    assert model.free(state)[1:] == ("eos", 2)
    net.save(tmp_path, inv)
    restored = writer.Translator.load(tmp_path)
    assert np.array_equal(restored.condition(image).vector, state.vector)
