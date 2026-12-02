"""Fit a recurrent image writer on native Chinese origin pages and missing-stage edits."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.origin_prose import OriginProseWriter, cell_densities, field_summary
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.prepare_grounded_origin_pairs import DB
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered

MODEL = ROOT / "models/sourced_history"
OUT = ROOT / "references/evidence/sourced_history_v1"
WORK = ROOT / "artifacts/sourced_history_v1"
STAGES = ("oracle", "bronze", "seal")
KEYS = ("甲骨文", "金文", "小篆", "字典釋義")
TYPES = ("full", "list", "reverse", *STAGES)
PROMPTS = {
    "en": [
        [
            "Explain the evolution of this character with its earlier forms and the original meaning.",
            "Show the history, the old forms in order, and the meaning.",
            "Give the full character history and its sense.",
        ],
        [
            "Show the historical forms in chronological order.",
            "List the forms, oldest first.",
            "Give the forms without the meaning.",
        ],
        [
            "List the historical forms in reverse order.",
            "Show the forms from late to early.",
            "Show the most recent form first and the earliest last.",
        ],
        ["Show its oracle-bone form.", "Give the oracle writing."],
        ["Show its bronze form.", "Give the bronze inscription."],
        ["Show its small seal form.", "Give the seal writing."],
    ],
    "zh": [
        [
            "請說明這個字的演變，依次展示古字形並解釋本義。",
            "這個字的歷史和本義是什麼？請按時序列出字形。",
            "請給我字源說明、各代寫法和原義。",
        ],
        [
            "按時序給我歷代字形。",
            "從早到晚只列出古字形。",
            "請只列歷史寫法，不用釋義。",
        ],
        [
            "把所有字形從晚到早排列。",
            "依古文字時代的倒序列出字形。",
            "反過來排列各時期的寫法。",
        ],
        ["請給我甲骨文。", "請展示甲骨字形。"],
        ["請給我金文。", "請展示青銅器銘文字形。"],
        ["請給我小篆。", "請展示篆文字形。"],
    ],
}
LABELS = (("Oracle ", "Bronze ", "Small seal "), ("甲骨文作", "金文作", "小篆作"))
LINE_END = (". ", "。")
GLOSS = ("The entry gives: ", "條目所載的釋義為：")
MISSING = ("No specimen is shown.", "本頁未收此字形。")


@lru_cache(12000)
def pixels(s):
    return rendered(s)


def rows(split=None, *, headword=None, database=DB):
    """Read a training partition or look up one headword using the same catalogue and raster rules."""
    if (split is None) == (headword is None):
        raise ValueError("Specify either a split or a headword")
    selection = "e.split=?" if split is not None else "e.headword=?"
    value = split if split is not None else headword
    sql = f"""SELECT e.headword,e.entry_id,e.family,e.fields,f.stage,f.label,i.pixels32
       FROM entry e JOIN form f USING(headword,entry_id) JOIN image i USING(svg_sha)
       WHERE {selection} AND f.has_ink=1 AND f.stage IN ('oracle','bronze','seal')
       ORDER BY e.headword,e.entry_id,f.stage,f.label"""
    records = {}
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as c:
        for head, eid, family, raw, stage, label, bits in c.execute(sql, (value,)):
            if eid not in records:
                note = " ".join((json.loads(raw).get("original_meaning") or "").split())
                note = note if note.startswith("Meaning ") and len(note) <= 128 else ""
                records[eid] = dict(
                    head=head, entry=eid, family=family, gloss=note, forms={}, labels={}
                )
            r = records[eid]
            ink = (1 - np.unpackbits(np.frombuffer(bits, np.uint8))).reshape(
                1, 32, 32
            ) * 255
            if (
                stage not in r["forms"]
                and ink.min() != ink.max()
                and not any(np.array_equal(ink, v) for v in r["forms"].values())
            ):
                r["forms"][stage] = ink
                r["labels"][stage] = label
    return [r for r in records.values() if r["forms"]]


def values(row):
    return [row["forms"].get(k) for k in STAGES] + [
        pixels(row["gloss"]) if row["gloss"] else None
    ]


def target(language, kind, mask):
    present = [j for j in range(3) if mask & (1 << j)]
    if kind >= 3:
        present = [kind - 3] if kind - 3 in present else []
    if not present:
        return [MISSING[language]]
    if kind == 2:
        present = present[::-1]
    parts = []
    for j in present:
        parts.extend([LABELS[language][j], j, LINE_END[language]])
    if kind == 0 and mask & 8:
        parts.extend([GLOSS[language], 3])
    elif language == 0:
        parts[-1] = "."
    return parts


def fit():
    if (OUT / "fit.json").exists():
        raise FileExistsError("Fit already recorded")
    torch.set_num_threads(1)
    MODEL.mkdir(exist_ok=True, parents=True)
    train = rows("train")
    forms = [values(r) for r in train]
    feature = (
        lambda a: field_summary(cell_densities(a))
        if a is not None
        else np.zeros(256, np.float32)
    )
    features = torch.from_numpy(np.stack([[feature(v) for v in box] for box in forms]))
    key = torch.from_numpy(np.stack([feature(pixels(k)) for k in KEYS]))
    masks = torch.tensor([[v is not None for v in box] for box in forms])
    words = sorted(
        {
            c
            for l in range(2)
            for k in range(6)
            for m in range(1, 16)
            for s in target(l, k, m)
            if isinstance(s, str)
            for c in s
        }
    )
    atlas = torch.from_numpy(np.concatenate([pixels(c) for c in words]))
    cap = len(words) + 1
    literal = {c: i + 1 for i, c in enumerate(words)}

    def program(parts):
        actions = []
        for piece in parts:
            actions.extend(
                [cap + piece] if isinstance(piece, int) else [literal[c] for c in piece]
            )
        return actions + [0]

    paths = [
        program(target(l, k, m)) for l in range(2) for k in range(6) for m in range(16)
    ]
    target_bank = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p) for p in paths], batch_first=True, padding_value=-100
    )
    qbank = torch.from_numpy(
        np.stack(
            [
                feature(pixels(s))
                for lang in PROMPTS.values()
                for group in lang
                for s in group
            ]
        )
    )
    qoffset = torch.tensor(
        [
            sum(len(g) for g in lang[:k]) + l * sum(map(len, PROMPTS["en"]))
            for l, lang in enumerate(PROMPTS.values())
            for k in range(6)
        ]
    )
    nq = torch.tensor([len(g) for lang in PROMPTS.values() for g in lang])
    receipt = {}
    for arm in ("once", "repeated"):
        torch.manual_seed(74931)
        net = OriginProseWriter(atlas, arm == "repeated")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
        gen = torch.Generator().manual_seed(74931)
        clock = time.monotonic()
        losses = []
        for step in range(2000):
            b = 24
            idx = torch.randint(len(train), (b,), generator=gen)
            avail = masks[idx].clone()
            # Random omission supplements naturally incomplete pages. Each page retains a specimen.
            remove = torch.rand((b, 4), generator=gen) < 0.12
            avail &= ~remove
            absent = ~avail[:, :3].any(1)
            avail[absent, :3] = masks[idx[absent], :3]
            typ = torch.randint(8, (b,), generator=gen).sub(2).clamp_min(0)
            lang = torch.randint(2, (b,), generator=gen)
            qg = 6 * lang + typ
            q = qbank[qoffset[qg] + (torch.rand(b, generator=gen) * nq[qg]).long()]
            perm = torch.rand((b, 4), generator=gen).argsort(1)
            inv = perm.argsort(1)
            usable = avail.gather(1, perm)
            m = (avail.long() * torch.tensor([1, 2, 4, 8])).sum(1)
            t = target_bank[qg * 16 + m]
            length = int((t != -100).sum(1).max())
            t = t[:, :length]
            copies = t >= cap
            t = torch.where(copies, cap + inv.gather(1, (t - cap).clamp(0, 3)), t)
            # The first needed copy address supervises read selection. For an absent
            # single form the frame is literal-only; no evidence address is supervised.
            any_copy = copies.any(1)
            first = (t.gather(1, copies.long().argmax(1)[:, None])[:, 0] - cap).clamp(
                0, 3
            )
            first = torch.where(any_copy, first, usable.long().argmax(1))
            mem, loc = net.encode(
                q,
                key[perm],
                features[idx].gather(1, perm[:, :, None].expand(-1, -1, 256)),
                usable,
                first,
            )
            history = F.pad(t[:, :-1].clamp_min(0), (1, 0), value=net.start)
            logits, _ = net.decode(mem, history)
            allowed = (~copies) | (t == cap + first[:, None]) | (arm == "repeated")
            supervision = t.masked_fill(~allowed, -100)
            errors = F.cross_entropy(
                logits.transpose(1, 2), supervision, reduction="none"
            )
            loss = (
                errors.sum(1) / (supervision != -100).sum(1)
            ).mean() + 0.25 * F.cross_entropy(loc[any_copy], first[any_copy])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            if step in (0, 499, 999, 1499, 1999):
                losses.append(float(loss.detach()))
                print(arm, step + 1, losses[-1], flush=True)
            if step in (0, 1999):
                path = (
                    MODEL / (arm + ".safetensors")
                    if step == 1999
                    else WORK / (arm + "-step1.safetensors")
                )
                save_file(net.state_dict(), str(path), metadata={"access": arm})
        receipt[arm] = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            seconds=time.monotonic() - clock,
            losses=losses,
            sha256=sha(path),
        )
    write_json(
        OUT / "fit.json",
        dict(
            rows=len(train),
            families=len({r["family"] for r in train}),
            with_note=sum(bool(r["gloss"]) for r in train),
            stage_count=dict(Counter(len(r["forms"]) for r in train)),
            steps=2000,
            batch=24,
            literals=len(words),
            arms=receipt,
            archive=sha(DB),
            reserved=sha(OUT / "questions.json"),
        ),
    )


if __name__ == "__main__":
    fit()
