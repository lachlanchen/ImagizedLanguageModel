"""Score frozen first-block motor logits against one original reference per external source."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load_file

from ilm.visual_lm import ordered_block_translation as b
from scripts.etym import fresh_translation_sources as corpus
from scripts.freeze_ordered_translation import OUT, MODEL, ROOT, read
from scripts.freeze_visual_usage import digest
from scripts.write_visual_usage import native

FREEZE = "75230bec1c0bbb0db331bdebd6f2089a4755e48118b7cd400d6807443d3e1528"
PROTO = ROOT / "references/ordered_translation_opening_protocol.md"
DEST = ROOT / "references/evidence/ordered_translation_opening/result.json"


def score(logits, target):
    predicted = logits.argmax(axis=1).tolist()
    costs = []
    for k, row in zip(target, logits, strict=True):
        shifted = row.astype(np.float64) - float(row.max())
        costs.append(
            None if k < 0 else float(np.logaddexp.reduce(shifted) - shifted[k])
        )
    return dict(
        chosen=predicted,
        correct=[k == t for k, t in zip(predicted, target, strict=True)],
        nll=costs,
    )


def four(cases):
    return {
        label: sum(1 for a, b in cases if (a, b) == pair)
        for label, pair in (
            ("both", (True, True)),
            ("own_only", (True, False)),
            ("exchange_only", (False, True)),
            ("neither", (False, False)),
        )
    }


def totals(rows, pos=None):
    pairs = []
    costs = [[], []]
    for row in rows:
        for j in range(len(row["target"])):
            if pos is not None and j != pos:
                continue
            arms = [row["own"], row["exchange"]]
            pairs.append(tuple(a["correct"][j] for a in arms))
            if row["target"][j] >= 0:
                for acc, a in zip(costs, arms):
                    acc.append(a["nll"][j])
    return dict(
        events=len(pairs),
        supported=len(costs[0]),
        unknown=len(pairs) - len(costs[0]),
        paired=four(pairs),
        own_correct=sum(a for a, _ in pairs),
        exchange_correct=sum(b for _, b in pairs),
        own_mean_nll=float(np.mean(costs[0])) if costs[0] else None,
        exchange_mean_nll=float(np.mean(costs[1])) if costs[1] else None,
    )


def summary(rows):
    quality = [0, 0, 0]
    loss = [0, 0, 0]
    no_nll = 0
    for r in rows:
        a, c = r["own"], r["exchange"]
        gain = sum(a["correct"]) - sum(c["correct"])
        quality[0 if gain > 0 else 1 if gain == 0 else 2] += 1
        available = [(x, y) for x, y in zip(a["nll"], c["nll"]) if x is not None]
        if available:
            diff = np.mean([y - x for x, y in available])
            loss[0 if diff > 1e-12 else 2 if diff < -1e-12 else 1] += 1
        else:
            no_nll += 1
    names = ("own_better", "tie", "exchange_better")
    return dict(
        sources=len(rows),
        events=totals(rows),
        positions=[totals(rows, i) for i in range(4)],
        complete=four(
            [(all(r["own"]["correct"]), all(r["exchange"]["correct"])) for r in rows]
        ),
        source_event_count=dict(zip(names, quality)),
        source_mean_nll=dict(zip(names, loss)),
        sources_without_finite_event=no_nll,
    )


@torch.inference_mode()
def run():
    freeze = OUT / "freeze.json"
    if digest(freeze) != FREEZE:
        raise ValueError("Wrong external freeze")
    receipt = read(freeze)
    for folder, bindings in ((OUT, receipt["files"]), (ROOT, receipt["bindings"])):
        for name, h in bindings.items():
            if digest(folder / name) != h:
                raise ValueError(f"Changed frozen file {name}")
    cases = read(OUT / "emissions.json")["cases"]
    if len(cases) != 128 or len({r["id"] for r in cases}) != 128:
        raise ValueError("Expected the entire external cohort")
    inv = b.glyph.Inventory.load(MODEL)
    index = {
        b.glyph.key(inv.blobs[j - b.glyph.OFFSET]): i
        for i, j in enumerate(inv.output, 1)
    }
    codec = b.EnglishCodec(len(index) + 1).eval()
    codec.load_state_dict(load_file(str(MODEL / "codec.safetensors")))
    by_domain = defaultdict(list)
    for i, r in enumerate(cases):
        by_domain[r["domain"]].append(i)
    donors = {}
    for members in by_domain.values():
        donors.update(zip(members, members[1:] + members[:1]))
    with np.load(OUT / "ordered_states.npz", allow_pickle=False) as arrays:
        offsets, vectors = arrays["offsets"], arrays["blocks"]
        if (
            offsets.shape != (129,)
            or offsets[0] != 0
            or np.any(np.diff(offsets) <= 0)
            or vectors.shape != (offsets[-1], 64)
            or vectors.dtype != np.float32
        ):
            raise ValueError("Invalid frozen vector intervals")
        logits = [
            codec.logits(torch.from_numpy(vectors[j])).numpy() for j in offsets[:-1]
        ]
    rows = []
    refs = corpus.references(freeze_path=freeze, freeze_sha256=FREEZE)
    with ZipFile(OUT / "pixels.zip") as images:
        for i, (case, ref) in enumerate(zip(cases, refs, strict=True)):
            donor = cases[donors[i]]
            ordered = case["arms"]["ordered"]
            exchanged = case["arms"]["exchanged"]
            if (
                case["id"] != ref.id
                or exchanged != {**donor["arms"]["ordered"], "donor_id": donor["id"]}
                or ordered["block_count"] != offsets[i + 1] - offsets[i]
            ):
                raise ValueError("Source, donor or block ledger differs")
            raw = images.read(ordered["png"] + ".png")
            if sha256(raw).hexdigest() != ordered["png"]:
                raise ValueError("Wrong output PNG")
            events = [index[k] for k in (native(raw)[0] if ordered["length"] else ())]
            if len(events) != ordered["length"]:
                raise ValueError("Wrong archived length")
            if ordered["stop"] == "eos":
                events.append(0)
            opening = events[:4]
            if logits[i][: len(opening)].argmax(-1).tolist() != opening:
                raise ValueError("Motor replay differs from archived opening")
            keys = native(ref.target_pngs[0])[0]
            if tuple(keys) != tuple(ref.target_keys[0]):
                raise ValueError("Canonical reference image differs")
            target = ([index.get(k, -2) for k in keys] + [0])[:4]
            rows.append(
                dict(
                    id=case["id"],
                    donor=donor["id"],
                    reference_id=ref.original_ids[0],
                    reference_png=sha256(ref.target_pngs[0]).hexdigest(),
                    target=target,
                    own=score(logits[i][: len(target)], target),
                    exchange=score(logits[donors[i]][: len(target)], target),
                )
            )
    return dict(
        protocol_sha256=digest(PROTO),
        script_sha256=digest(Path(__file__)),
        freeze_sha256=FREEZE,
        model_sha256=digest(MODEL / "codec.safetensors"),
        summary=summary(rows),
        cases=rows,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = run()
    payload = (
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    if DEST.exists() and DEST.read_bytes() != payload:
        raise ValueError("Existing diagnostic receipt differs")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    dest = DEST.with_suffix(".tmp")
    dest.write_bytes(payload)
    dest.replace(DEST)
    print(json.dumps(result["summary"], indent=2))
