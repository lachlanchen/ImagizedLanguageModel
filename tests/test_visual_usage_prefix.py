import math
import pytest
import torch

from ilm.visual_lm import usage_writer as core
from scripts import diagnose_visual_usage_prefix as probe


def test_surface_prefix_and_observed_word_boundaries():
    target = ("a", "b", probe.SPACE, "c")
    path, _ = probe.observed(target, ("a", "b", probe.SPACE, "d"), "eos")
    assert path == dict(
        stage="wrong_cell", matched_cells=3, first_word=True, position=3, event="d"
    )
    stopped, _ = probe.observed(target, ("a",), "eos")
    assert (
        stopped["stage"] == "early_eos"
        and stopped["position"] == 1
        and not stopped["first_word"]
    )
    longer, _ = probe.observed(("a",), ("a", "b"), "eos")
    assert longer["stage"] == "missed_eos" and not longer["first_word"]
    exact, _ = probe.observed(target, target, "eos")
    assert exact["stage"] == "exact" and exact["matched_cells"] == 4
    cap = ("a",) * core.CAP
    capped, events = probe.observed((*cap, "b"), cap, "cap")
    assert (
        capped["stage"] == "cap"
        and capped["first_word"] is None
        and len(events) == core.CAP
    )


def test_argmax_order_and_unseen_tile_has_physical_mass():
    logits = torch.zeros((3, 2))
    steps, scores = probe.describe_events(
        logits, [probe.EOS, "x"], ["x", "unknown", probe.EOS]
    )
    assert [e["winner"] for e in steps] == [probe.EOS] * 3
    assert steps[0]["gap"] == 0 and steps[1]["unseen"] and not steps[2]["unseen"]
    assert steps[1]["ref_logp"] == math.log(core.ESCAPE) - 1024 * math.log(256)
    assert scores.exp().sum(1).tolist() == pytest.approx([1 - core.ESCAPE] * 3)


@torch.inference_mode()
def test_teacher_force_includes_eos_and_rechecks_inconsistent_archive(monkeypatch):
    torch.set_num_threads(1)
    raw = [bytes([i] + [0] * 1023) for i in range(3)]
    keys = list(map(core.key, raw))
    inv = core.Inventory(raw, [core.OFFSET, core.OFFSET + 1])
    labels = [probe.EOS, *keys[:2]]
    net = core.Writer(
        inv, core.Config(width=12, heads=2, layers=1, ff=16, dropout=0)
    ).eval()
    net.out.weight.zero_()
    net.out.bias.copy_(torch.tensor([0.0, 2.0, 1.0]))

    def forbidden(*args, **kwargs):
        pytest.fail("Diagnostic called free generation")

    monkeypatch.setattr(net, "free", forbidden)
    src = core.source((core.OFFSET,), ())
    target = tuple(keys)  # the third tile can be observed but never freely written.
    refs = core.pad([(*inv.ids_of(target), core.END)], "cpu")
    cost, n = net.costs(core.pad([src], "cpu"), refs)
    mean = float(-cost / n)
    correct_archive = dict(pixels=(keys[0],) * core.CAP, stop="cap")
    entry = probe.evaluate_arm(net, inv, labels, src, target, correct_archive, mean)
    assert (
        entry["checks"] == []
        and entry["teacher_first_miss"] == 1
        and entry["position"] == 1
    )
    assert (
        entry["correct_steps"] == 1
        and entry["steps"][2]["unseen"]
        and len(entry["steps"]) == 4
    )
    altered = probe.evaluate_arm(
        net, inv, labels, src, target, dict(pixels=(), stop="eos"), mean
    )
    assert altered["checks"][0]["kind"] == "unresolved"
    assert altered["checks"][0]["archive_gap"] == pytest.approx(2)
    net.out.bias[0] = net.out.bias[1] - 1e-6
    cost, n = net.costs(core.pad([src], "cpu"), refs)
    tied = probe.evaluate_arm(
        net, inv, labels, src, target, dict(pixels=(), stop="eos"), float(-cost / n)
    )
    assert tied["checks"][0]["kind"] == "numerical_tie"
