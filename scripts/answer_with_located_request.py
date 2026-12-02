"""Locate what a pictured question asks by its printed fragments, then let a trained writer answer the familiar
question of that intent (claude-codex-link/locating-is-the-bottleneck.md).

A control for the writers of references/evidenced_origin_result.md, which answer familiar questions almost perfectly
and unfamiliar wordings poorly. Nothing here is trained. The question image is cut into its 32-pixel cells; a cell is
identified by its pixels; Codex's equal-weight fragment memory (ilm/visual_lm/glyph_request_memory.py), holding the
pictures of a training question bank, names the intent among the four (the full origin, the earlier form, the
language, the recorded meaning); the writer is then shown the first training question of that intent in place of
the question it was asked, and the page unchanged.

    python3 -m scripts.answer_with_located_request --page page.png --question question.png --output answer.png
    python3 -m scripts.answer_with_located_request ... --bank narrow --weights models/evidenced_origin/supported_narrow.safetensors

Prints the located intent, the question put to the writer, and the number of cells written.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.glyph_request_memory import RequestMemory, cell_ids, fragments
from scripts.predict_origin_request_intents import INTENTS, banks

try:
    from scripts.write_dictionary_stream import rendered
except ImportError:  # where that module's own imports are missing: the same cells, built as scripts.etym.dictionary_stream.tile builds them
    from scripts.etym.dictionary_parts import cell

    def rendered(text):
        out = np.zeros((len(text), 32, 32), np.uint8)
        for i, ch in enumerate(text):
            im = np.asarray(cell(ch, 0))
            left = (32 - im.shape[1]) // 2
            out[i, :, left : left + im.shape[1]] = im
        return out
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load

ROOT = Path(__file__).resolve().parents[1]


def locate(mem, cells):
    """The intent whose stored questions the pictured question is nearest to, and the four scores."""
    ids = cell_ids(np.ascontiguousarray(cells, np.uint8))
    queries = [mem.normalize(fragments(ids, order), weights) for order, weights in zip(mem.orders, mem.idf)]
    scores = []
    for g in range(len(mem.bank)):
        best = 0.0
        for w in range(len(mem.bank[g])):
            cos = [sum(v * q.get(f, 0) for f, v in known[g][w].items()) for q, known in zip(queries, mem.known)]
            best = max(best, sum(cos) / len(cos))
        scores.append(best)
    return int(np.argmax(scores)), scores


def memory(which="expanded"):
    narrow, expanded = banks()
    bank = expanded if which == "expanded" else narrow
    return RequestMemory([[np.ascontiguousarray(rendered(t), np.uint8) for t in group] for group in bank]), [group[0] for group in narrow]


_MEMORIES = {}


def located_question(question_cells, bank="expanded"):
    """For an evaluator: the cells of the familiar question that stands for the located intent, and the intent's name.
    `writer.write(located_question(q)[0], keys, values)` in place of `writer.write(q, keys, values)`."""
    if bank not in _MEMORIES:
        _MEMORIES[bank] = memory(bank)
    mem, familiar = _MEMORIES[bank]
    intent, _ = locate(mem, question_cells)
    return rendered(familiar[intent]), INTENTS[intent]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("page", "question", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--weights", type=Path, default=ROOT / "models/evidenced_origin/supported_narrow.safetensors")
    p.add_argument("--bank", choices=("expanded", "narrow"), default="expanded", help="the training questions the fragment memory holds")
    a = p.parse_args()
    torch.set_num_threads(1)
    mem, familiar = memory(a.bank)
    intent, scores = locate(mem, read_strip(a.question))
    _, keys, values = read_page(a.page)
    y, actions = load(a.weights).write(rendered(familiar[intent]), keys, values)
    if not len(y):
        raise SystemExit("The writer returned an empty reply.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    strip(y).save(a.output)
    print(f"intent={INTENTS[intent]} scores={[round(float(s), 3) for s in scores]} asked={familiar[intent]!r} cells={len(y)} stopped={actions[-1] == 0}")


if __name__ == "__main__":
    main()
