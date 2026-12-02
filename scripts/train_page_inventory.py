"""Matched historical writing fits with a balanced mixture of visible and absent evidence."""

from collections import Counter
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from ilm.visual_lm.origin_prose import (
    PageInventoryWriter,
    cell_densities,
    field_summary,
)
from scripts.train_sourced_history import (
    ROOT,
    DB,
    PROMPTS,
    KEYS,
    TYPES,
    rows,
    values,
    pixels,
    target,
    sha,
    write_json,
)

OUT = ROOT / "references/evidence/page_inventory_v1"
MODEL = ROOT / "models/page_inventory"
WORK = ROOT / "artifacts/page_inventory_v1"
STEPS = 3200


def question_bank():
    en_names = [
        [
            "oracle-bone form",
            "writing on animal bones",
            "oracle inscription",
            "tortoise-shell form",
            "bone inscription",
            "oracle writing",
        ],
        [
            "bronze form",
            "inscription on bronzes",
            "bronze-vessel form",
            "writing on a bronze vessel",
            "cast bronze inscription",
            "bronze script",
        ],
        [
            "small seal form",
            "small-seal inscription",
            "Qin seal form",
            "seal writing",
            "small seal script",
            "seal-script form",
        ],
    ]
    zh_names = [
        [
            "甲骨文",
            "龜甲上的字形",
            "刻在獸骨上的字",
            "卜辭字形",
            "甲骨刻辭",
            "龜甲獸骨文字",
        ],
        [
            "金文",
            "青銅器銘文",
            "鐘鼎上的寫法",
            "青銅器上的字",
            "銅器銘文字形",
            "鐘鼎文",
        ],
        ["小篆", "秦篆", "小篆體", "篆書字形", "小篆寫法", "秦代篆文字形"],
    ]
    patterns = {
        "en": [
            "Show the {}.",
            "Which is the {} in this entry?",
            "Could you copy its {} from the page?",
            "I only need the {}.",
            "For this character, what is the {}?",
            "Quote the {} if the source has one.",
        ],
        "zh": [
            "請抄出條目裡的{}。",
            "這個字的{}是什麼？",
            "我只看{}。",
            "有{}的記載嗎？",
            "想知道{}怎麼寫。",
            "請展示這一頁上的{}。",
        ],
    }
    multi = {
        "en": [
            [
                "Explain the history with the forms and the original meaning",
                "Present the old forms in order and include the recorded sense",
                "Show the writing over time and the meaning",
                "Display all the historical stages and quote the entry on what the character meant",
            ],
            [
                "Show only the forms from oldest to newest",
                "List the old forms without a gloss",
                "Show the attested writing in order, leaving out the meaning",
            ],
            [
                "List the forms from newest to oldest",
                "Give the historical spellings in reverse order",
                "Work back from the latest stage to the earliest",
            ],
        ],
        "zh": [
            [
                "依年代列出各代字形並附上條目的本義",
                "說明字的演變、歷代寫法和釋義",
                "展示古文字形並抄錄本書所載字義",
                "依時間展示形體並說明原義",
            ],
            [
                "由早到晚僅列出古字形",
                "依年代展示歷代寫法，省去字義",
                "順序列出古文字形即可",
            ],
            [
                "由晚到早列出歷代字形",
                "將古文字形按照年代倒序排列",
                "從最晚的寫法開始往前列舉",
            ],
        ],
    }
    bank = []
    for lang, names in [("en", en_names), ("zh", zh_names)]:
        for j, kind in enumerate(TYPES):
            qs = list(PROMPTS[lang][j])
            if j < 3:
                lead = (
                    ["", "For this entry, ", "Please ", "I would like you to "]
                    if lang == "en"
                    else ["", "請", "麻煩你", "讀完這一頁，請"]
                )
                for stem in multi[lang][j]:
                    for p in lead:
                        qs.append(
                            p
                            + (
                                stem[0].lower() + stem[1:]
                                if p and lang == "en"
                                else stem
                            )
                            + ("." if lang == "en" else "。")
                        )
            else:
                qs += [p.format(n) for p in patterns[lang] for n in names[j - 3]]
            bank.append(list(dict.fromkeys(qs)))
    return bank


def feature(x):
    return (
        field_summary(cell_densities(x)) if x is not None else np.zeros(256, np.float32)
    )


def main():
    if (OUT / "fit.json").exists():
        raise FileExistsError("The matched training result is frozen")
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    train = rows("train")
    data = [values(r) for r in train]
    features = torch.tensor(np.stack([[feature(x) for x in a] for a in data]))
    known = torch.tensor([[x is not None for x in a] for a in data])
    masks = (known[:, :3].long() * torch.tensor([1, 2, 4])).sum(1)
    eligible = {m: torch.where(masks.bitwise_and(m) == m)[0] for m in range(1, 8)}
    key = torch.tensor(np.stack([feature(pixels(k)) for k in KEYS]))
    bank = question_bank()
    frozen = json.loads((OUT / "questions.json").read_text())
    test = {q for lang in frozen.values() for forms in lang.values() for q in forms}
    assert not test.intersection(q for group in bank for q in group)
    qs = torch.tensor(np.stack([feature(pixels(q)) for group in bank for q in group]))
    lengths = torch.tensor([len(g) for g in bank])
    offsets = lengths.cumsum(0) - lengths
    targets = [
        target(lang, k, m) for lang in range(2) for k in range(6) for m in range(16)
    ]
    alphabet = sorted(
        {c for pieces in targets for p in pieces if isinstance(p, str) for c in p}
    )
    atlas = torch.from_numpy(np.concatenate([pixels(c) for c in alphabet]))
    cap = len(alphabet) + 1
    lookup = {c: i + 1 for i, c in enumerate(alphabet)}

    def actions(parts):
        out = []
        for p in parts:
            out.extend([cap + p] if isinstance(p, int) else [lookup[c] for c in p])
        return torch.tensor(out + [0])

    paths = torch.nn.utils.rnn.pad_sequence(
        [actions(t) for t in targets], batch_first=True, padding_value=-100
    )
    metrics = {}
    for arm in ("matched", "inventory"):
        torch.manual_seed(36891)
        net = PageInventoryWriter(atlas, arm == "inventory")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
        rng = torch.Generator().manual_seed(436891)
        b = 32
        pair = torch.arange(b)
        losses = []
        exposure = Counter()
        start = time.monotonic()
        for step in range(STEPS):
            m = torch.randint(1, 8, (b,), generator=rng)
            # Draw a genuine source that contains the requested subset. Independent donor
            # strokes decouple the historical label from the appearance of its value.
            idx = torch.stack(
                [
                    eligible[int(g)][
                        torch.randint(len(eligible[int(g)]), (1,), generator=rng)
                    ]
                    for g in m
                ]
            ).flatten()
            v = features[idx].clone()
            permitted = m[:, None].bitwise_and(torch.tensor([1, 2, 4])).ne(0)
            note = known[idx, 3] & (torch.rand(b, generator=rng) > 0.12)
            valid = torch.cat((permitted, note[:, None]), 1)
            for j in range(3):
                change = torch.rand(b, generator=rng) < 0.15
                donor = eligible[1 << j]
                v[change, j] = features[
                    donor[
                        torch.randint(len(donor), (int(change.sum()),), generator=rng)
                    ],
                    j,
                ]
            kind = torch.randint(6, (b,), generator=rng)
            lang = torch.randint(2, (b,), generator=rng)
            qg = 6 * lang + kind
            q = qs[offsets[qg] + (lengths[qg] * torch.rand(b, generator=rng)).long()]
            perm = torch.rand((b, 4), generator=rng).argsort(1)
            page_mask = valid.gather(1, perm)
            t = paths[qg * 16 + m + 8 * note.long()]
            t = t[:, : int(t.ne(-100).sum(1).max())]
            copy = t.ge(cap)
            t = torch.where(
                copy, cap + perm.argsort(1).gather(1, (t - cap).clamp(0, 3)), t
            )
            mem, first_score = net.encode(
                q, key[perm], v[pair[:, None], perm], page_mask
            )
            prev = F.pad(t[:, :-1].clamp_min(0), (1, 0), value=net.start)
            logits, _ = net.decode(mem, prev)
            loss = (
                F.cross_entropy(logits.transpose(1, 2), t, reduction="none").sum(1)
                / t.ne(-100).sum(1)
            ).mean()
            used = copy.any(1)
            if used.any():
                first = t[pair, copy.long().argmax(1)] - cap
                loss = loss + 0.25 * F.cross_entropy(first_score[used], first[used])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            exposure.update(m.tolist())
            if step in (0, 799, 1599, 2399, 3199):
                losses.append(float(loss.detach()))
                print(arm, step + 1, losses[-1], flush=True)
            if step in (0, STEPS - 1):
                path = (
                    MODEL / (arm + ".safetensors")
                    if step
                    else WORK / (arm + "-first.safetensors")
                )
                save_file(
                    net.state_dict(),
                    str(path),
                    metadata={
                        "access": "repeated",
                        "inventory": "on" if net.inventory else "off",
                    },
                )
        metrics[arm] = dict(
            seconds=time.monotonic() - start,
            parameters=sum(t.numel() for t in net.parameters()),
            stage_masks=exposure,
            checkpoint=sha(path),
            losses=losses,
        )
    assert metrics["matched"]["stage_masks"] == metrics["inventory"]["stage_masks"]
    write_json(
        OUT / "fit.json",
        dict(
            arms=metrics,
            train_entries=len(train),
            train_families=len({r["family"] for r in train}),
            wordings=sum(map(len, bank)),
            steps=STEPS,
            batch=b,
            source=sha(DB),
            panel=sha(OUT / "questions.json"),
        ),
    )


if __name__ == "__main__":
    main()
