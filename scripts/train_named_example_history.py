"""Teach a shared pictured reader when two names illustrate a request for every form."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from time import monotonic
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from ilm.visual_lm.stage_reader import StageReader
from scripts.train_page_inventory import ROOT, pixels, sha, write_json
from scripts.train_pictured_modifiers import MODEL, NAMES, requests
from scripts.train_shared_stage_reader import objective

OUT = ROOT / "references/evidence/named_example_history_v1"
DEST = ROOT / "models/named_example_history"
FRAMES = {
    "en": [
        [
            "Include {a} and {b} as examples in a complete oldest-first account, with the original meaning.",
            "I need all surviving forms, such as {a} and {b}, in date order. Please quote the headword's first sense too.",
            "Starting with the earliest record, copy every form on the page and its one meaning note. Remember {a} and {b}.",
            "The collection includes {a} and {b}. Give the whole series from early to late and explain the original sense.",
            "Please list the entry's forms in historical order, including {a} and {b} among them, and append the meaning.",
            "For this character, show all the attested writing from oldest to newest. Include the gloss and examples such as {a} and {b}.",
        ],
        [
            "Include {a} and {b} among all the forms you copy in chronological order. Leave out the definition.",
            "I need every form from early to late, such as {a} and {b}. Skip the meaning note.",
            "Copy the whole series, earliest first, including {a} and {b}. Forms only.",
            "The entry includes {a} and {b}. Can you list all its writing from oldest to newest without the gloss?",
            "Please give the complete dated sequence, with {a} and {b} among the examples. No definition please.",
            "For this character I need the full list from earliest onward; include examples like {a} and {b} but omit the meaning.",
        ],
        [
            "List every specimen from latest to earliest, including {a} and {b}. Give only the forms.",
            "The entry includes {a} and {b}. Copy its whole series backwards in time, without its original meaning.",
            "Please start with the newest form and finish with the oldest. Include all recorded forms, such as {a} and {b}. No gloss.",
            "Among the forms I need are {a} and {b}. Give all of them from recent to ancient, with no definition.",
            "Return all recorded shapes in reverse historical order, including both {a} and {b}. Leave the note out.",
            "Show the whole series of writing including {a} and {b}, starting at the late end and working back. Forms alone please.",
        ],
    ],
    "zh": [
        [
            "請將歷代字形由早至晚全部列出，包括{a}和{b}，並附此字本義。",
            "這頁有{a}與{b}等寫法。我要從古到今的完整形體和條目釋義。",
            "想看這個字所有有據的字樣，例如{a}、{b}，從早到晚排列，也請說明原意。",
            "請按年代抄全各個形體，把{a}和{b}也算進去，並告訴我字的本義。",
            "先從最早的字形排起，凡有記錄都請收錄，如{a}、{b}，最後附上原來的意思。",
            "此字的本義為何？也請按年代列舉頁上全部寫法，{a}和{b}只是其中兩例。",
        ],
        [
            "由早到晚抄全所有形體，包括{a}與{b}，略去釋義。",
            "請展示此字全部有據的寫法，如{a}、{b}，以最早者為首，不附本義。",
            "這頁舉有{a}和{b}等例。請按年代抄全字形，只要形體。",
            "我只需要完整的歷代字樣，從最早排到最近，{a}、{b}也都列入，不必解釋。",
            "所有收錄的形式都請抄下，包括{a}與{b}，由古到今，不要附字義。",
            "請將本頁的寫法依時間先後列全，如{a}和{b}都要，但免去意義說明。",
        ],
        [
            "由晚至早排列所有形體，包括{a}和{b}，不必釋義。",
            "這頁有{a}、{b}等寫法，請從最近的一例開始倒序列全，只給字形。",
            "請從晚期往前抄錄全部寫法，如{a}與{b}，不附本義。",
            "把歷代形體由新到舊列出來，連同{a}、{b}等所有例子，不要解釋。",
            "我要完整的反向年代次序，先列最新者，包含{a}與{b}在內，字樣即可。",
            "各個有據字形都要，包括{a}、{b}。請從最新排到最早，略去意思。",
        ],
    ],
}


def training_rows(named):
    rows = list(requests().items())
    numbers = (
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
        tuple("一二三四五六七八九"),
    )
    for lang_no, lang in enumerate(("en", "zh")):
        for left in range(3):
            for right in range(3):
                if left == right:
                    continue
                for i in range(3):
                    for j in range(3):

                        def field(k, n):
                            if named:
                                return NAMES[lang_no][k][n]
                            no = numbers[lang_no][3 * k + n]
                            return (
                                "specimen " + no if lang == "en" else "第" + no + "例"
                            )

                        a, b = field(left, i), field(right, j)
                        for op, frames in enumerate(FRAMES[lang]):
                            rows.extend(
                                (f.format(a=a, b=b), 6 * lang_no + op) for f in frames
                            )
    return rows


def main():
    dest = OUT / "fit.json"
    if dest.exists():
        raise FileExistsError(dest)
    OUT.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    parent = ModifierReader.load(MODEL / "ordered.npz")

    @lru_cache(None)
    def glyph(c):
        return ink_ids(pixels(c))[0]

    runs = {}
    for name, named in [("unnamed", False), ("named", True)]:
        start = monotonic()
        rows = training_rows(named)
        enc = [tuple(map(glyph, q)) for q, _ in rows]
        y = np.array([idx for _, idx in rows])
        freq = Counter(y)
        assert len(rows) == 6590 and len(set(enc)) == len(set(zip(enc, y)))
        w = np.array([1 / (12 * freq[k]) for k in y])
        model = StageReader(parent.anchors, "shared-stage")
        views = model.views([model.segment(seq) for seq in enc])
        fit = minimize(
            objective,
            np.zeros(8 * (model.dimensions + 1)),
            args=(model, views, y, w),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=500, gtol=1e-7, ftol=1e-12),
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        matrix = fit.x.reshape(8, -1)
        model.coef = matrix[:, :-1].astype(np.float32)
        model.bias = matrix[:, -1].astype(np.float32)
        path = DEST / (name + ".npz")
        model.save(path)
        saved = ModifierReader.load(path)
        scores = model.logits(views, model.coef, model.bias)
        for i in range(0, len(rows), 499):
            np.testing.assert_allclose(
                saved.locate(pixels(rows[i][0]))[1], scores[i], atol=1e-6
            )
        runs[name] = dict(
            sha256=sha(path),
            questions=len(rows),
            distinct_images=len(set(enc)),
            training_correct=int((scores.argmax(1) == y).sum()),
            by_class={str(k): v for k, v in sorted(freq.items())},
            seconds=monotonic() - start,
            iterations=fit.nit,
            bank_sha=sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        )
        print(name, runs[name], flush=True)
    write_json(
        dest,
        dict(
            source=sha(Path(__file__)),
            protocol=sha(ROOT / "references/named_example_history_protocol.md"),
            arms=runs,
        ),
    )


if __name__ == "__main__":
    main()
