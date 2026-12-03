from types import SimpleNamespace

import torch
from ilm.visual_lm import usage_writer as old
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import train_visual_cue_writer as fit, write_visual_cue as cli
from scripts.write_visual_usage import png


def fixture(tmp_path):
    blobs = [(bytes([i]) + bytes(1023)) for i in range(8)]
    inv = old.Inventory(blobs, [7, 8, 9, 10])
    model = old.Writer(inv, old.Config(width=16, heads=2, layers=1, ff=20, dropout=0.1))
    base = tmp_path / "base"
    base.mkdir()
    model.save(base, inv)
    keys = [old.key(b) for b in blobs]
    words = [(keys[0], keys[1]), (keys[2],)]
    net = CueWriter.from_parent(base, inv, words)
    return model, net, inv, blobs


def test_restore_parent_predicted_slot_and_decoder_gradients(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(37)
    base, net, inv, blobs = fixture(tmp_path)
    assert all(
        torch.equal(v, net.state_dict()[k]) for k, v in base.state_dict().items()
    )
    bank = SimpleNamespace(
        inputs=[old.source((10,), (8,)), old.source((10,), (9,))],
        outputs=[(8, 9, old.END), (9, old.END)],
    )
    src = old.pad(bank.inputs, "cpu")
    net.eval()
    mem, mask, logits = net.encode_with_cue(src)
    assert (
        mem.shape == (2, src.shape[1] + 1, 16)
        and not mask[:, -1].any()
        and logits.shape == (2, 2)
    )
    expected = net.cue_norm((logits / 0.5).softmax(-1) @ net.cue_values)
    torch.testing.assert_close(expected, mem[:, -1])
    one, real = fit.loss(net, bank, [0, 1], [0, 1], 1)
    two, wrong = fit.loss(net, bank, [0, 1], [1, 0], 1)
    assert real[0].item() == wrong[0].item() and one.item() != two.item()
    real[0].backward()
    assert (
        net.cue_values.grad.abs().sum() > 0 and net.cue_head.weight.grad.abs().sum() > 0
    )
    net.zero_grad()
    nll, _ = fit.loss(net, bank, [0], [-1], 0.4)
    assert torch.isfinite(nll)
    with torch.no_grad():
        net.out.bias[0] = 40
    stage = tmp_path / "terminal"
    stage.mkdir()
    net.save(stage, inv)
    restored, bank = CueWriter.load(stage)
    raw = [png(old.image_from_ink([b])) for b in (blobs[2], bytes([200]) * 1024)]
    a = cli.generate(net, inv, *raw)
    b = cli.generate(restored, bank, *raw)
    assert a == b and a[1]["stop"] == "eos" and a[1]["length"] == 0


def test_full_rehearsal_and_paired_label_marginal():
    bank = object.__new__(fit.Bank)
    bank.sides = [(4, 7, 9), (8, 9, 7), (0, 1, 4), (1, 4, 1)]
    bank.broad = [-1, 1, -1, 0]
    assert bank.batch("rehearsal", [0, 1], "genuine") == bank.batch(
        "rehearsal", [0, 1], "exchanged"
    )
    r, a = bank.batch("paired", [1, 0], "genuine")
    s, b = bank.batch("paired", [1, 0], "exchanged")
    assert r == s == [0, 1, 4, 8] and a == [1, 4, 7, 9] and b == [4, 1, 9, 7]
    steps = fit.schedule(36808, 2090)
    assert steps == fit.schedule(36808, 2090) and len(steps) == 2048
    assert set(range(36808)) == {i for k, idx in steps if k == "rehearsal" for i in idx}
    assert set(range(2090)) == {i for k, idx in steps if k == "paired" for i in idx}
    assert fit.rate_scale(100) == 1 and fit.rate_scale(2048) == 0.1
