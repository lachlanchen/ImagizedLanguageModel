"""Recount stored pixel streams and probe a free, two-fact question on four versions of each entry."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import gzip
import json
import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.lexical_clause import STOP
from scripts.etym.dictionary_parts import sha
from scripts.etym.word_graph import PROMPTS
from scripts.lexical_clause_data import EVIDENCE, MODELS, RUN
from scripts.lexical_request_data import PRIVATE
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import load


def contains(output, value):
    return any(
        np.array_equal(output[i : i + len(value)], value)
        for i in range(len(output) - len(value) + 1)
    )


def png(ink):
    f = BytesIO()
    strip(ink).save(f, format="PNG")
    return f.getvalue()


def main():
    dest = EVIDENCE / "recount.json"
    if dest.exists():
        raise FileExistsError(dest)
    result = json.loads((EVIDENCE / "score.json").read_text())
    for name, digest in result["archive"].items():
        assert sha(RUN / name) == digest
    with gzip.open(RUN / "emissions.jsonl.gz", "rt") as f, np.load(
        RUN / "physical_cells.npz"
    ) as atlas:
        physical = atlas["ink"]
        assert physical.shape[1:] == (32, 32)
        hashes = [
            sha256(np.ascontiguousarray(physical[json.loads(line)]).tobytes()).digest()
            for line in f
        ]
    tally = defaultdict(Counter)
    with gzip.open(RUN / "trials.jsonl.gz", "rt") as f:
        for line in f:
            _, _, panel, _, _, arm, _, _, pages = json.loads(line)
            hits = [
                [hashes[y] == hashes[t] and stop for y, t, stop in page]
                for page in pages
            ]
            tally[panel + "/" + arm].update(
                n=1,
                correct=sum(hits[0]),
                both=int(all(hits[0])),
                both_pages=int(len(hits) == 2 and all(hits[0] + hits[1])),
            )
    for key, vals in tally.items():
        assert all(v == result["counts"][key + "/all"][k] for k, v in vals.items())
    # New question after fitting, one word and the language in a single autonomous reply.
    # Fix a real head and keys on all four counterfactual pages. Score inclusion of both
    # full value strips; incidental substrings count, making this a permissive criterion.
    torch.set_num_threads(2)
    net = load(MODELS / "localized.safetensors")
    cards = json.loads((PRIVATE / "fresh-cards.json").read_text())
    pairs = list(cards.items())
    keys = [rendered(PROMPTS[k][0]) for k in ("ancestor", "language")]
    totals = Counter()
    with ZipFile(RUN / "two_fact_pngs.zip", "w", compression=ZIP_DEFLATED) as archive:
        for i, (w, data) in enumerate(pairs):
            other = next(
                v
                for _, v in pairs[i + 1 :] + pairs[:i]
                if all(data[k] != v[k] for k in ("ancestor", "language"))
            )
            q = rendered(
                f"Explain the origin of {w}. Give both its earlier form and the language it came from."
            )
            emitted = []
            chosen = []
            for a, b in product(range(2), repeat=2):
                values = [
                    rendered((data, other)[a]["ancestor"]),
                    rendered((data, other)[b]["language"]),
                ]
                y, row, actions = net.answer(rendered(w), q, keys, values)
                archive.writestr(f"{i:03}/{a}{b}.png", png(y))
                emitted.append(y)
                chosen.append(row)
                totals["pages"] += 1
                totals["both_values_in_output"] += int(
                    all(contains(y, v) for v in values)
                )
                totals["selected_value_in_output"] += int(contains(y, values[row]))
                totals["stops"] += int(actions[-1] == STOP)
            assert len(set(chosen)) == 1
            ignored = ((0, 1), (2, 3)) if chosen[0] == 0 else ((0, 2), (1, 3))
            totals["families"] += 1
            totals["invariant_to_other_fact"] += int(
                all(np.array_equal(emitted[x], emitted[y]) for x, y in ignored)
            )
    write_json(
        dest,
        dict(
            recount=dict(tally),
            two_fact=dict(totals),
            two_fact_archive=sha(RUN / "two_fact_pngs.zip"),
            prompt="Explain the origin of {head}. Give both its earlier form and the language it came from.",
            proof=sha(Path("formal/span_list/OneRowReply.lean")),
        ),
    )
    print(totals)


if __name__ == "__main__":
    main()
