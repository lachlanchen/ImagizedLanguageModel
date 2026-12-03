"""Freeze two source-only DEV likelihood matrices; replace optical inputs at example cells."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from ilm.visual_lm import usage_writer as motor
from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
OUT = ROOT / "references/evidence/visual_usage_novel_ink"
REG = ROOT / "references/visual_usage_novel_ink_protocol.md"
MODEL = ROOT / "models/visual_usage_writer"
PREP_SHA = "a11b077d573da40ebf6fd09eabcf87b5a4466a64c59fe074902b0233bd5d06b0"
FIT_SHA = "dfd2fb838a013b3a520aa0fc7c6e78e6ed95fbe2fd31ccc29fe705f889b03401"


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def ink_permutation(keys):
    def ordering(k):
        return sha256(("usage-novel-example-ink-v1|" + k).encode()).digest(), k

    order = sorted(set(keys), key=ordering)
    return dict(zip(order, order[1:] + order[:1], strict=True))


def pictured(seq, bank):
    buf = BytesIO()
    data.strip(seq, bank).save(buf, format="PNG")
    with Image.open(BytesIO(buf.getvalue())) as im:
        keys, _ = motor.read_image(im)
    verify(seq == keys, "Native source PNG disagrees")
    return keys, sha256(buf.getvalue()).hexdigest()


def conditional(net, inv, head, example, targets, swaps=None):
    h = inv.ids_of(head)
    x = inv.ids_of(example)
    source = torch.tensor([motor.source(h, x)])
    hook = None
    calls = []
    if swaps is not None:

        def optical_input(module, args):
            (actual,) = args
            verify(torch.equal(actual, net.ink[source]), "Unexpected projection input")
            values = actual.clone()
            for i, k in enumerate(example, start=2 + len(h)):
                if k in swaps:
                    values[0, i] = net.ink[inv.ids[swaps[k]]]
            calls.append(1)
            return (values,)

        hook = net.eye.register_forward_pre_hook(optical_input)
    try:
        memory, mask = net.encode(source)
    finally:
        if hook is not None:
            hook.remove()
    verify(len(calls) == int(swaps is not None), "Projection hook cardinality")
    ends = [(*inv.ids_of(t), motor.END) for t in targets]
    cost, count = net.costs_with_memory(
        memory.expand(2, -1, -1), mask.expand(2, -1), motor.pad(ends, "cpu")
    )
    return (-cost / count).tolist()


@torch.inference_mode()
def freeze(out):
    fit_path = MODEL / "fit.json"
    verify(
        data.native.hashfile(fit_path) == FIT_SHA
        and data.native.hashfile(data.RECEIPT) == PREP_SHA,
        "Release pins changed",
    )
    fit = json.loads(fit_path.read_bytes())
    for p, h in fit["files"].items():
        verify(data.native.hashfile(MODEL / p) == h, f"Model file changed: {p}")
    verify(
        data.native.hashfile(Path(motor.__file__))
        == fit["pins"]["ilm/visual_lm/usage_writer.py"],
        "Network implementation changed",
    )
    net, inv = motor.Writer.load(MODEL)
    bank = data.palette()
    known = frozenset(inv.ids)
    cases = list(data.dev_sources())
    unseen = {
        k for c in cases for e in c["examples"] for k in e["keys"] if k not in known
    }
    perm = ink_permutation(unseen)
    all_keys = set(
        k
        for c in cases
        for v in [c["head"]] + [s["keys"] for s in c["examples"] + c["candidates"]]
        for k in v
    )
    inv.add(all_keys, bank)
    net.update_ink(inv)
    changed_keys = {
        k
        for k, d in perm.items()
        if not torch.equal(net.ink[inv.ids[k]], net.ink[inv.ids[d]])
    }
    recs = []
    occurrences = Counter()
    for c in cases:
        h, hpng = pictured(c["head"], bank)
        targets, target_sha = zip(
            *(pictured(v["keys"], bank) for v in c["candidates"]), strict=True
        )
        verify(
            len(targets) == 2 and len(c["examples"]) == 2 and targets[0] != targets[1],
            "Invalid roster",
        )
        blind = conditional(net, inv, h, (), targets)
        ex = []
        for v in c["examples"]:
            x, xpng = pictured(v["keys"], bank)
            eligible = [i for i, k in enumerate(x) if k in changed_keys]
            occurrences.update(k for k in x if k in perm)
            real = conditional(net, inv, h, x, targets)
            identity = conditional(net, inv, h, x, targets, {})
            swapped = conditional(net, inv, h, x, targets, perm)
            verify(real == identity, "No-op optical hook moved likelihoods")
            verify(eligible or real == swapped, "Unmodified query changed")
            ex.append(
                dict(
                    id=v["id"],
                    png_sha256=xpng,
                    changed_example_positions=eligible,
                    changed_positions_also_in_head=sum(x[i] in h for i in eligible),
                    conditional_real=real,
                    conditional_permuted=swapped,
                )
            )
        recs.append(
            dict(
                id=c["id"],
                head_png_sha256=hpng,
                examples=ex,
                head_only=blind,
                candidates=[
                    dict(id=v["id"], png_sha256=p)
                    for v, p in zip(c["candidates"], target_sha, strict=True)
                ],
            )
        )
    verify(
        len(recs)
        == json.loads(data.RECEIPT.read_bytes())["counts"]["dev"]["selected_heads"],
        "Missing DEV head",
    )
    mapping = {
        k: dict(donor=v, optics_differ=k in changed_keys, positions=occurrences[k])
        for k, v in perm.items()
    }
    (out / "permutation.json").write_bytes(data.native.line(mapping))
    data.native.write_gzip(
        out / "likelihoods.jsonl.gz", (data.native.line(r) for r in recs)
    )
    prep = json.loads(data.RECEIPT.read_bytes())
    receipt = dict(
        protocol_sha256=data.native.hashfile(REG),
        code_sha256=data.native.hashfile(Path(__file__)),
        preparation_sha256=PREP_SHA,
        fit_sha256=FIT_SHA,
        weights_sha256=fit["files"]["writer.safetensors"],
        dev_sources_sha256=prep["files"]["dev.sources.jsonl.gz"],
        cpu_threads=torch.get_num_threads(),
        precision="fp32, highest, one example per encoder pass",
        heads=len(recs),
        novel_shapes=len(perm),
        changed_shapes=len(changed_keys),
        freeze_files={p.name: data.native.hashfile(p) for p in sorted(out.iterdir())},
    )
    (out / "freeze.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    verify(not OUT.exists(), "Existing likelihood freeze")
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "freeze"
        stage.mkdir()
        receipt = freeze(stage)
        stage.rename(OUT)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
