from collections import Counter
import torch
from ilm.visual_lm import usage_writer as base
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import intervene_visual_cue_slot as audit


def test_rarest_then_leftmost_excludes_subwords_and_shared_surface():
    vocab = {tuple(w): i for i, w in enumerate(("red", "blue", "reddish", "tan"))}

    def find(seq, other):
        return audit.choose(
            tuple(seq),
            tuple(other),
            set("abcdefghijklmnopqrstuvwxyz"),
            vocab,
            Counter({0: 2, 1: 1, 2: 7, 3: 1}),
        )

    cue, count = find("red. blue, tan, blue", "red blueish")
    assert cue["word"] == tuple("blue") and cue["span"] == (5, 9) and count == 2
    assert find("reddish", "reddish")[0] is None
    assert find("red", "reddish")[0]["word"] == tuple("red")


@torch.inference_mode()
def test_only_memory_slot_changes_and_full_loss_and_free_match():
    torch.set_num_threads(1)
    torch.manual_seed(341)
    blobs = [bytes([i]) * 1024 for i in range(6)]
    inv = base.Inventory(blobs, [7, 8, 9])
    keys = [base.key(b) for b in blobs]
    net = CueWriter(
        inv,
        base.Config(width=12, heads=2, layers=1, ff=16, dropout=0),
        [(k,) for k in keys[:3]],
    ).eval()
    net.cue_values.normal_()
    net.out.bias[0] = 40
    src = base.pad([base.source((7,), (8, 9))], "cpu")
    memories, logits = audit.slot_memories(net, src, 0, 1)
    expected, mask = net.encode(src)
    torch.testing.assert_close(expected, memories["native"][0])
    for m, k in memories.values():
        assert torch.equal(m[:, :-1], expected[:, :-1]) and torch.equal(k, mask)
    for k, i in (("own", 0), ("mate", 1)):
        torch.testing.assert_close(
            memories[k][0][0, -1], net.cue_norm(net.cue_values[i])
        )
    correct_weights = (logits[0, 1:] / 0.5).softmax(0)
    torch.testing.assert_close(
        memories["absent"][0][0, -1], net.cue_norm(correct_weights @ net.cue_values[1:])
    )
    targets = (7, 8, 10)
    results = audit.losses(net, memories, targets, (0, 1))
    for k, (m, mask) in memories.items():
        costs, n = net.costs_with_memory(
            m, mask, base.pad([(*targets, base.END)], "cpu")
        )
        assert abs(results[k]["nll"] - float(costs / n)) < 2e-4
        assert results[k]["events"] == 4
    assert (
        audit.free_with_memory(net, src, *memories["native"])
        == net.free(src)
        == [([], "eos")]
    )
