"""What matching printed fragments locates on the question panels of the evidenced-origin comparison.

Codex's writers (references/evidenced_origin_result.md) answer four intents (the full origin, the earlier form, the
language, the recorded meaning) asked in English or Chinese. Under familiar questions they are nearly perfect; under
new wording most replies answer another intent. This control separates locating from writing: Codex's equal-weight
fragment comparator (ilm/visual_lm/glyph_request_memory.py, unchanged; a cell identified by its character) is given
the same training question bank as a writer, narrow or expanded, and asked which of the four intents each panel
question has. No model and no page is involved.

The banks are rebuilt from the source of scripts/evidenced_origin_data.py and scripts/train_pictured_origin_prose.py
(their constants only, so that nothing heavy is imported).

    python3 scripts/predict_origin_request_intents.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence/evidenced_origin_v1"
INTENTS = ("origin", "term", "language", "gloss")


class Cell:
    def __init__(self, c):
        self.c = c

    def tobytes(self):
        return self.c.encode("utf-32-le")


def strip(text):
    return [Cell(c) for c in text]


def constant(src, name, closer):
    start = src.index(f"\n{name} = ") + 1
    return src[start:src.index(closer, start) + len(closer)]


def banks():
    a = (ROOT / "scripts/train_pictured_origin_prose.py").read_text()
    b = (ROOT / "scripts/evidenced_origin_data.py").read_text()
    scope = dict(json=json, ROOT=ROOT)
    exec(constant(a, "QUESTIONS", "\n)\n"), scope)
    for name in ("NARROW", "NOUNS", "FRAMES", "TAILS"):
        exec(constant(b, name, "\n]\n"), scope)
    start = b.index("\ndef questions(expanded):") + 1
    exec(b[start:b.index("\n\n\n", start)], scope)
    return scope["questions"](False), scope["questions"](True)


def score(grm, mem, text):
    """The comparator's score of a question for each group: over the group's wordings, the best mean cosine across the
    four orders (what `RequestMemory.scores(...).mean(axis=2).max(axis=1)` gives when the groups are of one size)."""
    cells = grm.cell_ids(strip(text))
    queries = [mem.normalize(grm.fragments(cells, order), weights) for order, weights in zip(mem.orders, mem.idf)]
    out = []
    for g in range(len(mem.bank)):
        best = 0.0
        for w in range(len(mem.bank[g])):
            cos = [sum(v * q.get(f, 0) for f, v in known[g][w].items()) for q, known in zip(queries, mem.known)]
            best = max(best, sum(cos) / len(cos))
        out.append(best)
    return out


def main():
    spec = importlib.util.spec_from_file_location("grm", ROOT / "ilm/visual_lm/glyph_request_memory.py")
    grm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grm)
    narrow, expanded = banks()
    res = dict(comparator="ilm/visual_lm/glyph_request_memory.py, equal weights on the four orders; a cell is its character",
               bank_wordings=dict(narrow=[len(g) for g in narrow], expanded=[len(g) for g in expanded]), intents=list(INTENTS),
               note="identified = the question's own intent scores highest among the four; ties count as wrong. Each panel question is asked of 40 entries in the comparison, so k of 4 identified bounds the located replies at 40 k of 160.", panels={})
    for bank_name, bank in (("narrow", narrow), ("expanded", expanded)):
        mem = grm.RequestMemory([[strip(t) for t in group] for group in bank])
        for panel in ("panel", "qualified", "paraphrases"):
            prompts = json.loads((EVID / f"{panel}.json").read_text())["prompts"]
            out = {}
            for key, texts in prompts.items():
                lang, intent = key.split("/")
                want = INTENTS.index(intent)
                got = []
                for t in texts:
                    s = score(grm, mem, t)
                    best = max(s)
                    got.append(INTENTS[s.index(best)] if sum(x == best for x in s) == 1 else "tie")
                out[key] = dict(identified=sum(g == intent for g in got), of=len(texts), given=got, in_bank=sum(t in bank[want] for t in texts))
            res["panels"][f"{panel}/{bank_name}"] = out
    (EVID / "fragment_intents.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for name, out in res["panels"].items():
        row = lambda lang: " / ".join(f"{out[f'{lang}/{i}']['identified']}" for i in INTENTS if f"{lang}/{i}" in out)
        print(f"{name:24s} English {row(0)}   Chinese {row(1)}   (of {next(iter(out.values()))['of']} each; origin / earlier form / language / meaning)")


if __name__ == "__main__":
    main()
