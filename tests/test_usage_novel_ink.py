from hashlib import sha256

import torch

from ilm.visual_lm import usage_writer as model
from scripts.etym.freeze_usage_novel_ink import conditional, ink_permutation
from scripts.etym.score_usage_novel_ink import join


def test_permutation_is_global_bijective_and_fixed_without_two_shapes():
    assert ink_permutation([]) == {}
    assert ink_permutation(["x", "x"]) == {"x": "x"}
    perm = ink_permutation("cabbbc")
    assert perm == ink_permutation("abc")
    assert set(perm.values()) == set("abc") and all(k != v for k, v in perm.items())


@torch.inference_mode()
def test_same_novel_shape_in_head_example_and_candidate():
    torch.set_num_threads(1)
    raw = [bytes([i]) * 1024 for i in (3, 75, 247)]
    a, b, c = [sha256(r).hexdigest() for r in raw]
    inv = model.Inventory(raw[:1], [model.OFFSET])
    net = model.Writer(inv, model.Config(width=12, heads=2, layers=1, ff=16)).eval()
    inv.add([b, c], dict(zip((a, b, c), raw, strict=True)))
    net.update_ink(inv)
    captures = []

    def capture(module, args, output):
        captures.append(args[0].clone())

    handle = net.eye.register_forward_hook(capture)
    try:
        conditional(net, inv, (b,), (a, b), [(a, b), (a,)], {b: c})
    finally:
        handle.remove()
    h, x, y = inv.ids_of((a, b, c))
    expected = [model.DEFINE, x, model.SEP, h, y]
    assert len(captures) == 2 and torch.equal(captures[0][0], net.ink[expected])
    assert torch.equal(captures[1][0], net.ink[[model.BOS, h, x]])
    assert torch.equal(captures[1][1], net.ink[[model.BOS, h, model.END]])


def test_join_uses_half_of_two_conditional_margins_and_first_tie():
    c = dict(
        id="h",
        head_only=[-3, -5],
        examples=[
            dict(
                id="a",
                changed_example_positions=[0],
                conditional_real=[-3, -5],
                conditional_permuted=[-4, -5],
            ),
            dict(
                id="b",
                changed_example_positions=[],
                conditional_real=[-4, -4],
                conditional_permuted=[-4, -4],
            ),
        ],
    )
    r = join(c, dict(id="h", targets=[0, 1]))
    assert r["real_both"] and not r["permuted_both"]
    assert r["D_real"] == 1 and r["D_permuted"] == 0.5 and r["eligible_queries"] == 1
