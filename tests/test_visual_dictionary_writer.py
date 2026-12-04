from collections import Counter
import math

import torch

from ilm.visual_lm import usage_writer as motor
from scripts import train_visual_dictionary_writer as fit


def test_sweeps_preserve_usage_and_dictionary_boundary():
    broad = fit.schedule(31, 7, presentations=31, batch=4)
    repeated = fit.schedule(6, 7, presentations=31, batch=4)
    assert [ids for k, ids in broad if k == "usage"] == [
        ids for k, ids in repeated if k == "usage"
    ]
    assert [k for k, _ in repeated] == (["dictionary"] * 4 + ["usage"]) * 2
    assert len(repeated[-2][1]) == 3
    for sched, size in [(broad, 31), (repeated, 6)]:
        ids = [i for k, b in sched if k == "dictionary" for i in b]
        for start in range(0, len(ids), size):
            part = ids[start : start + size]
            assert len(set(part)) == len(part)
        assert len(set(ids)) == size


def test_registered_schedule_and_geometry():
    for n in (fit.OLD, fit.TOTAL):
        result = fit.schedule(n, fit.USAGES)
        assert len(result) == fit.STEPS
        assert Counter(k for k, _ in result) == {"dictionary": 3296, "usage": 824}
        assert len(result[-2][1]) == 13
        assert sum(len(b) for k, b in result if k == "dictionary") == 158173
    observed = fit.geometry([(5, 3, 0, 0, 0, 0), (3, 4, 2, 1, 1, 1)])
    assert (observed["source_events"], observed["target_events"]) == (8, 7)
    assert (
        observed["encoder_pairs"],
        observed["decoder_pairs"],
        observed["cross_pairs"],
    ) == (50, 32, 40)
    assert observed["escape_target_rows"] == observed["escape_target_cells"] == 1
    assert fit.rate(160) == 0.00015 and fit.rate(fit.STEPS) == 0.000015


def test_unseen_native_prefix_and_escape_preserve_original_motor(tmp_path):
    known, new = bytes(1024), bytes([127]) * 1024
    inv = motor.Inventory([known], [motor.OFFSET])
    net = motor.Writer(
        inv, motor.Config(width=8, heads=2, ff=12, layers=1, dropout=0, max_len=16)
    ).eval()
    inv.add([motor.key(new)], {motor.key(new): new})
    net.update_ink(inv)
    fresh = inv.ids[motor.key(new)]
    assert fresh == net.known and net.address[fresh].item() == -1
    assert torch.allclose(net.ink[fresh], torch.full((256,), 127 / 255))
    src, tgt = fit.tensors([(motor.source([fresh], ()), (fresh, motor.END))], "cpu")
    total, count = net.costs(src, tgt)
    assert count.item() == 2 and total.item() > 1024 * math.log(256) - math.log(
        motor.ESCAPE
    )
    net.save(tmp_path, inv)
    restored, original = motor.Writer.load(tmp_path)
    assert motor.key(new) not in original.ids and restored.known == net.known
    original.add([motor.key(new)], {motor.key(new): new})
    restored.update_ink(original)
    assert torch.equal(restored.costs(src, tgt)[0], total)
