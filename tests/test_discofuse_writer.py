from collections import defaultdict
from io import BytesIO

import numpy as np
import torch

from ilm.visual_lm.discofuse_writer import DiscourseWriter
from ilm.visual_lm.discourse_actions import BEGIN, BREAK, OPS, PAD, STOP, batch_for


class TinyIndex:
    bank_ids = [0, 19]

    def __init__(self):
        self.bank_routes = defaultdict(list)
        for pos, w in enumerate(self.bank_ids):
            for op, v in enumerate(self.variants(w)):
                self.bank_routes[v].append((pos, op))

    def variants(self, w):
        # Four failed edits share the identity, and appending punctuation changes it.
        return (w, w, w, w, w + 1, w + 2, w + 3, w + 4)

    def emit(self, w, op):
        return self.variants(w)[op]

    def features_for(self, words):
        a = np.asarray(words)
        return (
            np.sin(np.maximum(a, 0)[..., None] + np.arange(200)) * (a >= 0)[..., None]
        ).astype("float32")


def test_sparse_paths_match_exhaustive_distribution_and_gradient():
    torch.manual_seed(120)
    index = TinyIndex()
    model = DiscourseWriter(2, hidden=8)
    examples = [([0, 0, 10**7], [[0, 10**7 + 4], [19]]), ([19], [[21], [19]])]
    data = batch_for(index, examples)
    joint = model.token_logp(data)
    src, history = data["src"], data["history_ids"]
    bank, ptr, ops, action, _ = model._heads(
        model._source(src, data["src_features"]), src, data["history_features"], history
    )
    dense = []
    for i, (words, _) in enumerate(examples):
        vals = []
        for t, target in enumerate(data["targets"][i].tolist()):
            masses = {STOP: action[i, t, 2].exp(), BREAK: action[i, t, 1].exp()}
            for ids, q in ((index.bank_ids, bank[i, t]), (words, ptr[i, t])):
                for pos, w in enumerate(ids):
                    for op in range(OPS):
                        dest = index.emit(w, op)
                        masses[dest] = (
                            masses.get(dest, 0) + (q[pos] + ops[i, t, op]).exp()
                        )
            torch.testing.assert_close(sum(masses.values()), torch.tensor(1.0))
            vals.append(masses[target].log() if target != PAD else joint.new_zeros(()))
        dense.append(torch.stack(vals))
    dense = torch.stack(dense)
    torch.testing.assert_close(joint, dense)
    torch.testing.assert_close(model.sequence_logp(data), dense.sum(1))
    torch.testing.assert_close(model(data), -dense.sum(1).mean())
    a = torch.autograd.grad(-joint.sum(), tuple(model.parameters()), retain_graph=True)
    b = torch.autograd.grad(-dense.sum(), tuple(model.parameters()))
    for x, y in zip(a, b, strict=True):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
    # Masking source PAD precedes convolution and pointer normalization.
    data["src_features"][1, 1:] = 1e4
    single = batch_for(index, [examples[1]])
    torch.testing.assert_close(
        model.sequence_logp(data)[1], model.sequence_logp(single)[0]
    )


@torch.no_grad()
def test_greedy_pools_aliases_before_argmax_and_matches_teacher_forcing():
    index = TinyIndex()
    net = DiscourseWriter(2, 8)
    for v in net.parameters():
        v.zero_()
    # STOP beats every individual word path, but all routes to surface 0 together win.
    net.action.bias.copy_(torch.tensor([0.72, 0.08, 0.20]).log())
    src = [0, 0]
    groups, meta = net.generate(src, index.features_for(src), index, max_steps=3)
    assert groups == [[0, 0, 0]] and not meta["stopped"] and meta["trace"] == [0, 0, 0]
    batch = batch_for(index, [(src, [[0, 0, 0], [0]])])
    cond = net.token_logp(batch)[0, :3]
    torch.testing.assert_close(cond, torch.tensor(meta["logp"]), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        cond[0].exp(), torch.tensor(0.72 * (0.5 * 0.5 + 0.5) * 0.5)
    )
    buf = BytesIO()
    torch.save(net.state_dict(), buf)
    buf.seek(0)
    restored = DiscourseWriter(2, 8)
    restored.load_state_dict(torch.load(buf, weights_only=True))
    assert restored.generate(src, index.features_for(src), index, 3) == (groups, meta)

    net.action.bias.copy_(torch.tensor([-3.0, 2.0, -5.0]))
    groups, meta = net.generate(src, index.features_for(src), index, 2)
    assert (
        groups == [[], [], []]
        and meta["trace"] == [BREAK, BREAK]
        and not meta["stopped"]
    )
    net.action.bias.copy_(torch.tensor([-3.0, -2.0, 5.0]))
    groups, meta = net.generate(src, index.features_for(src), index)
    assert groups == [[]] and meta["trace"] == [STOP] and meta["stopped"]
    batch["targets"] = torch.tensor([[STOP]])
    batch["history_ids"] = torch.tensor([[BEGIN]])
    batch["history_features"] = torch.zeros(1, 1, 200)
    batch["bank_match"] = batch["src_match"] = torch.empty((0, 4), dtype=torch.long)
    torch.testing.assert_close(net.sequence_logp(batch), torch.tensor(meta["logp"]))


def test_no_alias_is_impossible_and_rare_reachable_mass_keeps_gradient():
    index = TinyIndex()
    m = DiscourseWriter(2, 8)
    b = batch_for(index, [([19], [[0], [0]])])
    assert b["src_match"].shape == (0, 4)
    with torch.no_grad():
        m.words.bias.copy_(torch.tensor([-300.0, 300.0]))
    logp = m.sequence_logp(b)
    assert logp.item() < -1000 and torch.isfinite(logp).all()
    (-logp.sum()).backward()
    assert m.words.bias.grad[0] < -1.9
    b["bank_match"] = b["bank_match"][:0]
    assert torch.isneginf(m.sequence_logp(b)).all()


def test_recurrent_free_history_agrees_with_parallel_teacher_forcing():
    torch.manual_seed(781)
    model = DiscourseWriter(2, 16).eval()
    index = TinyIndex()
    src = [0, 0, 19]
    with torch.no_grad():
        model.action.bias.add_(torch.tensor([9.0, 0.0, 0.0]))
    groups, meta = model.generate(src, index.features_for(src), index, 5)
    assert len(groups) == 1 and len(groups[0]) == 5 and not meta["stopped"]
    batch = batch_for(index, [(src, [groups[0], [0]])])
    torch.testing.assert_close(
        model.token_logp(batch)[0, :5], torch.tensor(meta["logp"])
    )
    assert max(meta["logp"]) - min(meta["logp"]) > 1e-3

    with torch.no_grad():
        model.action.bias.copy_(torch.tensor([0.0, 9.0, 0.0]))
        model.after_break.copy_(torch.linspace(-1, 1, 16))
    _, meta = model.generate(src, index.features_for(src), index, 4)
    assert meta["trace"] == [BREAK] * 4
    batch.update(
        targets=torch.full((1, 4), BREAK),
        history_ids=torch.tensor([[BEGIN, BREAK, BREAK, BREAK]]),
        history_features=torch.zeros(1, 4, 200),
        src_match=torch.empty((0, 4), dtype=torch.long),
        bank_match=torch.empty((0, 4), dtype=torch.long),
    )
    torch.testing.assert_close(model.token_logp(batch)[0], torch.tensor(meta["logp"]))
