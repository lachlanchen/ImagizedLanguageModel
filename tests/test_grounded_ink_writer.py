"""Numerical checks for the marginal, witnesses and visible state of the optical writer."""

import numpy as np
import pytest
import torch

from ilm.visual_lm.grounded_ink import BREAK, GroundedInkWriter, render_answer
from ilm.visual_lm.natural_reason import read_runs, shape


def test_surface_likelihood_matches_explicit_address_and_spelling_paths():
    torch.manual_seed(9)
    a, b = bytes([24]) * 1024, bytes([208]) * 1024
    net = GroundedInkWriter((a, b))
    src = [a, a, b]
    # a has two addresses, a stored word and a one-glyph spelling; ab only has spelling.
    sample = dict(
        src=src,
        regions=[1, 2, 3],
        groups=[[a], [a + b]],
        witnesses=[[True, False, True], [False, True, False]],
    )
    obs, stats = net.loss([sample], 0.25)
    eye = lambda seq: torch.from_numpy(np.stack([shape(x) for x in seq]))[None]
    src_ids = torch.tensor([[1, 1, 2]])
    hidden = net.encode(eye(src), torch.tensor([sample["regions"]]))
    bp, pp, route, att, ctx, _ = net.heads(
        hidden, eye([b"", a, b"", a + b]), torch.tensor([[-1, 1, BREAK, 3]]), src_ids
    )

    # Compute each spelled word's probability transition by transition. Index zero ends it.
    def spell(t, ids):
        state = torch.tanh(net.glyph_initial(ctx[:, t])).unsqueeze(0)
        path = torch.ones(())
        prev = 0
        for pos, target in enumerate([*ids, 0]):
            s, state = net.speller(net.glyph_embedding(torch.tensor([[prev]])), state)
            logits = net.glyph_readout(s).flatten()
            if pos == 0:
                path = path * logits[1:].softmax(0)[target - 1]
            else:
                path = path * logits.softmax(0)[target]
            prev = target
        return route[0, t, 1].exp() * path

    first = bp[0, 0, 1].exp() + pp[0, 0, :2].exp().sum() + spell(0, [1])
    p = first * route[0, 1, 2].exp() * spell(2, [1, 2]) * bp[0, 3, 0].exp()
    evidence = (att[0, 0, [0, 2]].exp().sum().log() + att[0, 2, 1]) / -2
    torch.testing.assert_close(obs, -p.log() / 4 + 0.25 * evidence)
    assert stats["positions"] == 4 and stats["annotated"] == 2
    obs.backward()
    assert all(
        torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
    )


def test_unseen_ink_requires_copy_and_breaks_are_preserved():
    a, foreign = bytes([11]) * 1024, bytes([52]) * 1024
    net = GroundedInkWriter((a,))
    row = dict(src=[foreign], regions=[2], groups=[[foreign]], witnesses=None)
    assert torch.isfinite(net.loss([row])[0])
    row["src"] = [a]
    with pytest.raises(ValueError, match="no optical emission path"):
        net.loss([row])
    assert read_runs(render_answer([[], [a], [], [foreign], []])) == [
        [],
        [a],
        [],
        [],
        [foreign],
        [],
    ]
