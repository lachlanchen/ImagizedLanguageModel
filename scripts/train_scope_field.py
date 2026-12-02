"""Train matched visual scope readers on reciprocal expressions and ordinary questions."""

from functools import lru_cache
import itertools
import json
import random
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.origin_prose import cell_densities
from ilm.visual_lm.scope_field import OPERATIONS, ScopeField
from scripts.evidenced_origin_data import NOUNS, questions
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.etym.dictionary_stream import tile
from scripts.lexical_request_data import ZH, DIRECT, CONTRAST
from scripts.train_dictionary_parts import write_json

OUT = ROOT / "references/evidence/scope_field_v1"
MODELS = ROOT / "models/scope_field"
WORK = ROOT / "artifacts/scope_field_v1"
STAGES = OPERATIONS[4:]
EN_STAGE = [
    [
        "oracle bone form",
        "oracle-bone form",
        "oracle inscription",
        "oracle bone character",
        "form on the divination bones",
    ],
    [
        "bronze form",
        "bronze script",
        "bronze vessel inscription",
        "bronze character",
        "writing from the bronzes",
    ],
    [
        "small seal form",
        "small seal script",
        "seal-script character",
        "seal form",
        "small-seal character",
    ],
]
EXTENDED = {
    "en": [
        "Copy the item marked {a} in the dictionary. Skip the item marked {b} in the dictionary.",
        "Do not show the field labelled {b} on the page. Please show the field labelled {a} on the page.",
        "Keep the information in the row headed {a} from this table. Drop the information in the row headed {b} from this table.",
        "Leave out the value under {b} in this dictionary. Write the value under {a} in this dictionary.",
        "I have the {b} already. I need the {a}.",
        "I need the {a}. I have the {b} already.",
        "Please omit {b}. Include {a}.",
        "Please include {a}. Omit {b}.",
    ],
    "zh": [
        "請抄錄字典裡面這個條目中所列的{a}的具體內容。請省略字典裡面這個條目中所列的{b}的具體內容。",
        "不用寫出表內專門記錄關於{b}的那一部分。請寫出表內專門記錄關於{a}的那一部分。",
        "請列出這張表格中稱作{a}的資料。不要列出這張表格中稱作{b}的資料。",
        "我已知道{b}。我需要{a}。",
        "我需要{a}。我已知道{b}。",
        "排除{b}，列出{a}。",
        "保留{a}，略過{b}。",
    ],
}


def training_rows():
    rng = random.Random(73951)
    rows = []
    for i, group in enumerate(questions(True)):
        rows.extend((s, i, -1, -1, -1, -1, -1) for s in group)
    for lang_id, lang in enumerate(("en", "zh")):
        names = [list(g[lang_id]) for g in NOUNS]
        names.extend(EN_STAGE if lang == "en" else [ZH[s] for s in STAGES])
        for i, aliases in enumerate(names):
            for a, direct in itertools.product(aliases, DIRECT[lang]):
                q = direct.format(a)
                pos = q.index(a)
                rows.append((q, i, pos, pos + len(a), -1, -1, -1))
        for group in (range(4), range(4, 7)):
            for i, j in itertools.permutations(group, 2):
                for _ in range(160):
                    a, b = rng.choice(names[i]), rng.choice(names[j])
                    frame = rng.choice(CONTRAST[lang] + EXTENDED[lang])
                    # Bracket the inserted spans before their actual spelling is known.
                    skeleton = frame.format(a="\x01", b="\x02")
                    before_a = skeleton.split("\x01")[0].replace("\x02", b)
                    before_b = skeleton.split("\x02")[0].replace("\x01", a)
                    q = frame.format(a=a, b=b)
                    rows.append(
                        (
                            q,
                            i,
                            len(before_a),
                            len(before_a) + len(a),
                            j,
                            len(before_b),
                            len(before_b) + len(b),
                        )
                    )
    return list(dict.fromkeys(rows))


def main():
    if (OUT / "fit.json").exists():
        raise FileExistsError("Both readers have already been fitted")
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True, parents=True)
    rows = training_rows()
    chars = sorted(set("".join(x[0] for x in rows)))
    alphabet = {c: i + 1 for i, c in enumerate(chars)}
    eye = torch.from_numpy(
        cell_densities(
            np.stack([np.zeros((32, 32), np.uint8)] + [tile(c) for c in chars])
        )
    )
    texts = [torch.tensor([alphabet[c] for c in r[0]], dtype=torch.int32) for r in rows]
    lengths = torch.tensor([len(s) for s in texts])
    grid = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True)
    data = torch.tensor([r[1:] for r in rows])
    elapsed = {}
    for mode in ("local", "persistent"):
        torch.manual_seed(73951)
        net = ScopeField(mode == "persistent")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0012)
        sampler = torch.Generator().manual_seed(73953)
        start = time.monotonic()
        for step in range(1400):
            ids = torch.randint(len(rows), (40,), generator=sampler)
            sizes = lengths[ids]
            x = eye[grid[ids, : sizes.max()].long()]
            target, begin, end, foil, left, right = data[ids].T
            logits, logw, types = net(x, sizes)
            positions = torch.arange(x.size(1))[None, :]
            spans = (positions >= begin[:, None]) & (positions < end[:, None])
            other = (positions >= left[:, None]) & (positions < right[:, None])
            supervised = begin >= 0
            loss = F.cross_entropy(logits, target)
            if supervised.any():
                scope = -logw.masked_fill(~spans, 0).sum(1) / spans.sum(1).clamp_min(1)
                labels = torch.where(spans, target[:, None], foil[:, None]).expand_as(
                    spans
                )
                selected = spans | other
                loss = (
                    loss
                    + 0.4 * scope[supervised].mean()
                    + 0.5 * F.cross_entropy(types[selected], labels[selected])
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        path = MODELS / (mode + ".safetensors")
        save_file(net.state_dict(), str(path), metadata={"field": mode})
        elapsed[mode] = dict(
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in net.parameters()),
            sha256=sha(path),
            last_loss=float(loss.detach()),
        )
        print(mode, elapsed[mode], flush=True)
    write_json(
        OUT / "fit.json",
        dict(
            models=elapsed,
            steps=1400,
            batch=40,
            rows=len(rows),
            optical_shapes=len(chars),
            panel=sha(OUT / "panel.json"),
            source=sha(ROOT / "scripts/train_scope_field.py"),
        ),
    )


if __name__ == "__main__":
    main()
