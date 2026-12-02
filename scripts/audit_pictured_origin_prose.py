"""Independent image recount, word-order reading and controls using the same held entries."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import gzip
import json
import numpy as np
from PIL import Image
import torch
from scripts.audit_lexical_clause import contains
from scripts.etym.dictionary_parts import sha
from scripts.prepare_pictured_origin_prose import OUT, WORK, MODEL, KEYS, digest
from scripts.train_pictured_origin_prose import QUESTIONS, records
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import load as old_model
from scripts.write_pictured_origin_prose import load


def positions(seq, part):
    return [
        i
        for i in range(len(seq) - len(part) + 1)
        if np.array_equal(seq[i : i + len(part)], part)
    ]


def main():
    dest = OUT / "raw_audit.json"
    if dest.exists():
        raise FileExistsError(dest)
    scores = json.loads((OUT / "score.json").read_text())
    assert sha(WORK / "outputs.zip") == scores["outputs_sha256"]
    torch.set_num_threads(1)
    meta = json.loads((OUT / "panel.json").read_text())
    lookup = {r["head"]: r for r in records("held")}
    rows = [lookup[h] for h in meta["heads"]]
    donors = [
        next(
            v
            for v in rows[i + 1 :] + rows[:i]
            if v["family"] != r["family"]
            and all(v["values"][j] != r["values"][j] for j in (0, 1))
        )
        for i, r in enumerate(rows)
    ]
    ink = lru_cache(maxsize=4096)(rendered)
    tally = defaultdict(Counter)
    with gzip.open(WORK / "trials.jsonl.gz", "rt") as fp, ZipFile(
        WORK / "outputs.zip"
    ) as z:
        for line in fp:
            rec = json.loads(line)
            r = rows[rec["case"]]
            donor = donors[rec["case"]]
            a, b = rec["variant"]
            vs = [(r, donor)[which]["values"][i] for i, which in enumerate((a, b))]
            blob = z.read(rec["image"]) if rec["image"] else b""
            if blob:
                assert sha256(blob).hexdigest() == rec["image_sha256"]
                with Image.open(BytesIO(blob)) as im:
                    gray = 255 - np.asarray(im.convert("L"))
                shaped = gray.reshape(32, -1, 32).transpose(1, 0, 2)
            else:
                shaped = np.zeros((0, 32, 32), np.uint8)
            stopped = rec["stopped"]
            eq = np.array_equal(shaped, ink(rec["reference"])) and stopped
            pos = [positions(shaped, ink(v)) for v in vs]
            assert eq == rec["exact"] and [bool(x) for x in pos] == rec["value_present"]
            stat = tally[rec["arm"] + "/" + str(rec["query"])]
            stat.update(n=1, exact=int(eq), both=int(stopped and all(pos)))
            if all(pos) and rec["query"] == 0 and stopped:
                term_first = r["text"].index(r["values"][0]) < r["text"].index(
                    r["values"][1]
                )
                stat["both_in_source_order"] += int(
                    (pos[0][0] < pos[1][0]) == term_first
                )
    frozen = old_model()
    new = load(MODEL / "repeated.safetensors")
    probes = defaultdict(Counter)
    for r in rows:
        order = sorted(
            [j for j, t in enumerate(r["values"]) if t],
            key=lambda j: digest(r["head"] + "|" + str(j)),
        )
        keys = [ink(KEYS[j]) for j in order]
        vals = [ink(r["values"][j]) for j in order]
        for kind in (0, 1, 2):
            y, _, acts = frozen.answer(
                ink(r["head"]), ink(meta["queries"][kind]), keys, vals
            )
            present = [contains(y, ink(v)) for v in r["values"][:2]]
            probes["previous/" + str(kind)].update(
                n=1,
                stopped=int(acts[-1] == 0),
                both=int(all(present)),
                requested_only=int(
                    kind > 0 and present[kind - 1] and not present[2 - kind]
                ),
            )
            y, path = new.write(ink(QUESTIONS[kind][0]), keys, vals)
            present = [contains(y, ink(v)) for v in r["values"][:2]]
            probes["familiar/" + str(kind)].update(
                n=1,
                stopped=int(path[-1] == 0),
                both=int(all(present)),
                exact_single=int(
                    kind > 0
                    and path[-1] == 0
                    and np.array_equal(y, ink(r["values"][kind - 1]))
                ),
            )
    for k, v in tally.items():
        assert all(scores["counts"][k][m] == v[m] for m in ("n", "both", "exact"))
    from scripts.train_dictionary_parts import write_json

    write_json(dest, dict(physical=dict(tally), diagnostic=dict(probes)))
    print(dict(probes))


if __name__ == "__main__":
    main()
