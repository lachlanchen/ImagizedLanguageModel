"""Fit matched optical readers from the same labelled pictured instructions."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from scripts.author_pictured_modifiers import OUT, WORK
from scripts.train_page_inventory import (
    ROOT,
    TYPES,
    pixels,
    question_bank,
    sha,
    write_json,
)

MODEL = ROOT / "models/pictured_modifiers"
# Phrase identities supervise training. The saved reader contains only optical fingerprints.
NAMES = [
    [
        [
            "oracle bone",
            "oracle-bone",
            "oracle inscription",
            "bone inscription",
            "tortoise shell",
        ],
        ["bronze", "bronze inscription", "bronze script", "bronze vessel"],
        ["small seal", "small-seal", "seal script", "Qin seal"],
        ["gloss", "definition", "original meaning", "meaning note", "sense", "meaning"],
        ["oldest", "earliest", "earlier", "early", "ancient"],
        ["latest", "newest", "most recent", "recent", "modern"],
    ],
    [
        ["甲骨文", "甲骨", "卜辭", "龜甲"],
        ["金文", "鐘鼎", "青銅", "銅器"],
        ["小篆", "秦篆", "篆書"],
        ["釋義", "字義", "本義", "意思", "意義", "解釋", "義訓"],
        ["最早", "最古", "古", "早", "先秦"],
        ["最新", "最晚", "今", "晚", "最近"],
    ],
]
SELECT = [
    [
        "Copy A, leave out B.",
        "Omit B and give me A.",
        "I already have B. Please show A.",
        "Only A, even if the page gives B.",
        "Choose between B and A. Of the two, I need the latter.",
        "Choose between A and B. Of the two, I need the former.",
        "Please include A but exclude B.",
        "Skip B. What does the entry show for A?",
        "I have a copy of B, so transcribe A for me.",
        "From this entry take A. You can ignore B.",
    ],
    [
        "請給我A，省去B。",
        "略去B，只抄A。",
        "B我已經有了，請展示A。",
        "只要A，即使本頁也收了B。",
        "B與A之中，我要後者。",
        "A與B之中，我要前者。",
        "保留A，刪除B。",
        "跳過B，請問本頁的A怎麼寫？",
        "已知B，想看A。",
        "先談A就好，B不必列出。",
    ],
]
GLOSS = [
    [
        [
            "Please include G.",
            "Quote the G too.",
            "I also need the G.",
            "With the G as given on the page.",
            "Add the G.",
        ],
        [
            "Please omit G.",
            "Leave out the G.",
            "I do not need the G.",
            "Without the G.",
            "Skip the G.",
        ],
    ],
    [
        ["請附上G。", "也抄錄G。", "我還要G。", "連同原來的G一起列出。", "包括G。"],
        ["請略去G。", "不需要G。", "不要抄錄G。", "不附G。", "省下G。"],
    ],
]
ORDER = [
    [
        "Show the forms from A to B.",
        "List the writing in sequence, starting with the A and ending with the B.",
        "First show the A, then work toward the B.",
        "Please arrange all recorded forms A first, B last.",
    ],
    [
        "字形由A到B排列。",
        "請列出歷代寫法，從A開始，直到B。",
        "先抄A的形體，再往B排列。",
        "展示所有字形，A在前，B在後。",
    ],
]


def requests():
    qs = {q: i for i, group in enumerate(question_bank()) for q in group}

    def register(q, g):
        if q in qs and qs[q] != g:
            raise ValueError((q, g, qs[q]))
        qs[q] = g

    for l, names in enumerate(NAMES):
        base = 6 * l
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                for a in names[i]:
                    for b in names[j]:
                        for frame in SELECT[l]:
                            register(
                                frame.replace("A", a).replace("B", b), base + 3 + i
                            )
        for start, end, kind in [(4, 5, 1), (5, 4, 2)]:
            for a in names[start]:
                for b in names[end]:
                    for frame in ORDER[l]:
                        seq = frame.replace("A", a).replace("B", b)
                        register(seq, base + kind)
                        # English and Chinese both admit note-bearing earliest-first accounts.
                        if kind == 1:
                            for side in range(2):
                                for j, tail in enumerate(GLOSS[l][side]):
                                    gloss = names[3][
                                        (j + len(a) + len(b)) % len(names[3])
                                    ]
                                    register(
                                        seq
                                        + (" " if l == 0 else "")
                                        + tail.replace("G", gloss),
                                        base + side,
                                    )
    return qs


def main():
    result = OUT / "fit.json"
    if result.exists():
        raise FileExistsError(result)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    qs = requests()

    @lru_cache(None)
    def cell(c):
        return ink_ids(pixels(c))[0]

    def encode(text):
        return tuple(cell(c) for c in text)

    anchors = [[encode(s) for lang in NAMES for s in lang[k]] for k in range(6)]
    encoded = [encode(q) for q in qs]
    y = np.array(list(qs.values()))
    # Every training string must induce the same cell sequence as joint rendering.
    for q in list(qs)[::151]:
        assert encode(q) == ink_ids(pixels(q))
    assert len({cell(c) for q in qs for c in q}) == len(
        set("".join(qs))
    ), "Training alphabet has colliding ink"
    fits = {}
    for mode in ("local", "pooled", "ordered"):
        now = time.monotonic()
        reader = ModifierReader(anchors, mode)
        mat = reader.matrix(encoded)
        learner = LogisticRegression(
            C=5, class_weight="balanced", solver="lbfgs", max_iter=500, tol=1e-5
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            learner.fit(mat, y)
        reader.coef, reader.bias = (
            learner.coef_.astype(np.float32),
            learner.intercept_.astype(np.float32),
        )
        path = MODEL / (mode + ".npz")
        reader.save(path)
        saved = ModifierReader.load(path)
        assert np.array_equal(
            learner.predict(mat), (mat @ saved.coef.T + saved.bias).argmax(1)
        )
        fits[mode] = dict(
            seconds=time.monotonic() - now,
            training_correct=int((learner.predict(mat) == y).sum()),
            bytes=path.stat().st_size,
            sha256=sha(path),
            iterations=learner.n_iter_.tolist(),
        )
    write_json(
        result,
        dict(
            wordings=len(qs),
            by_group={str(k): v for k, v in sorted(Counter(qs.values()).items())},
            arms=fits,
            training_sha256=sha256(
                json.dumps(qs, ensure_ascii=False).encode()
            ).hexdigest(),
            sklearn=__import__("sklearn").__version__,
        ),
    )


if __name__ == "__main__":
    main()
