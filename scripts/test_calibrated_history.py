"""Verify calibration transfer on separately reserved catalogue families with all source edits."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.audit_sourced_history import physical_reference
from scripts.evaluate_page_inventory import versions, infer, png, asked
from scripts.train_page_inventory import (
    OUT,
    MODEL,
    WORK,
    TYPES,
    KEYS,
    rows,
    pixels,
    sha,
    write_json,
)
from scripts.train_sourced_history import STAGES
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load


def cohorts():
    archive = rows("sealed")
    by_id = {r["entry"]: r for r in archive}
    published = json.loads((OUT / "replication.json").read_text())["entries"]
    original = [by_id[r["entry"]] for r in published if not r["example"]]
    used = {r["family"] for r in original}
    for split in ("train", "development"):
        used.update(r["family"] for r in rows(split))
    fresh = []
    counts = Counter()
    for row in sorted(
        archive,
        key=lambda r: sha256(
            ("calibration-confirm|" + r["family"] + r["entry"]).encode()
        ).digest(),
    ):
        full = len(row["forms"]) == 3
        if row["family"] not in used and counts[full] < 16:
            fresh.append(row)
            used.add(row["family"])
            counts[full] += 1
    assert counts[False] and counts[True]
    return {"replication": original, "confirmation": fresh}


def main():
    dest = OUT / "calibrated_results.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    author = json.loads((OUT / "second_author.json").read_text())["questions"]
    bank = MODEL / "pictured_cues.npz"
    router = PicturedCues(bank)
    question_order = list(
        dict.fromkeys(q for g in author.values() for qs in g.values() for q in qs)
    )
    original = [pixels(q) for q in question_order]
    route = {
        q: router.locate(v)[0] for q, v in zip(question_order, original, strict=True)
    }
    sets, stats = defaultdict(dict), defaultdict(Counter)
    answer_store = set()
    examples = {}
    metadata = {}
    n = 0
    choices = json.loads((OUT / "calibration.json").read_text())["arms"]
    writers = {}
    for arm in ("matched", "inventory"):
        config = choices[arm]["binding"]
        weights = MODEL / (arm + ".safetensors")
        assert config["weights"] == sha(weights) and config["bank"] == sha(bank)
        writers[arm] = (
            load(weights),
            router.cues + router.select(config["indices"]) + original,
        )
    with ZipFile(WORK / "calibrated_outputs.zip", "w", ZIP_DEFLATED) as z, gzip.open(
        WORK / "calibrated_readings.jsonl.gz", "wt"
    ) as log:

        def store(image):
            if not image:
                return ""
            key = sha256(image).hexdigest() + ".png"
            if key not in answer_store:
                z.writestr(key, image)
                answer_store.add(key)
            return key

        for cohort, panel in cohorts().items():
            metadata[cohort] = [
                dict(
                    head=r["head"],
                    entry=r["entry"],
                    family=r["family"],
                    stages=r["labels"],
                )
                for r in panel
            ]
            for i, r in enumerate(panel):
                for v, order, visible in versions(i, r, panel, False):
                    page = png(
                        pack_page(
                            pixels(r["head"]),
                            [pixels(KEYS[j]) for j in order],
                            [visible[j] for j in order],
                        )
                    )
                    pg = store(page)
                    _, keys, vals = read_page(BytesIO(page))
                    fields = {
                        s: visible[j]
                        for j, s in enumerate(STAGES)
                        if visible[j] is not None
                    }
                    requested = list(asked(author, v, None))
                    for arm, (net, cues) in writers.items():
                        outputs = []
                        for out, path in infer(net, cues, keys, vals, False):
                            outputs.append(
                                (
                                    out,
                                    path[-1] == 0,
                                    store(png(strip(out))) if len(out) else "",
                                )
                            )
                        for lang, k, j, q in requested:
                            g = 6 * int(lang == "zh") + TYPES.index(k)
                            gold, _ = physical_reference(lang, k, fields, r["gloss"])
                            actions = {
                                "direct": 24 + question_order.index(q),
                                "first": route[q],
                                "calibrated": 12 + route[q],
                                "intended": 12 + g,
                            }
                            for mode, idx in actions.items():
                                y, stop, file = outputs[idx]
                                ok = bool(stop and np.array_equal(y, gold))
                                pre = "/".join((cohort, arm, mode, lang))
                                names = [pre + "/" + k + "/" + v]
                                if k in STAGES:
                                    names.append(
                                        pre
                                        + "/single/"
                                        + ("present" if k in fields else "absent")
                                    )
                                for name in names:
                                    stats[name].update(
                                        n=1, exact=int(ok), stopped=int(stop)
                                    )
                                if k == "full" and len(r["forms"]) == 3:
                                    sets[pre, i, j][v] = ok
                                record = dict(
                                    cohort=cohort,
                                    index=i,
                                    page=pg,
                                    version=v,
                                    arm=arm,
                                    mode=mode,
                                    lang=lang,
                                    kind=k,
                                    slot=j,
                                    question=q,
                                    chosen=idx,
                                    expected=g,
                                    exact=ok,
                                    stopped=stop,
                                    member=file,
                                )
                                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                                n += 1
                                if (cohort, arm, mode, v) == (
                                    "confirmation",
                                    "matched",
                                    "calibrated",
                                    "original",
                                ):
                                    tag = lang + "-" + ("pass" if ok else "miss")
                                    if tag not in examples:
                                        examples[tag] = dict(record, head=r["head"])
                                        d = MODEL / "examples" / "calibrated" / tag
                                        d.mkdir(parents=True, exist_ok=True)
                                        (d / "page.png").write_bytes(page)
                                        strip(pixels(q)).save(d / "question.png")
                                        if file:
                                            (d / "answer.png").write_bytes(z.read(file))
                                        actual, trace = net.write(cues[idx], keys, vals)
                                        assert (
                                            np.array_equal(actual, y)
                                            and (trace[-1] == 0) == stop
                                        )
    pairs = defaultdict(Counter)
    for (pre, _, _), hit in sets.items():
        assert len(hit) == 6
        pairs[pre].update(n=1, exact=int(all(hit.values())))
    baseline = json.loads((OUT / "routing.json").read_text())
    for k, c in pairs.items():
        cohort, arm, mode, lang = k.split("/")
        if cohort == "replication" and mode in ("direct", "first"):
            assert (
                c
                == baseline["edits"][
                    f'replication/external/{arm}/{("fragment" if mode=="first" else "direct")}/{lang}'
                ]
            )
    write_json(
        dest,
        dict(
            entries=metadata,
            groups=stats,
            edits=pairs,
            readings=n,
            examples=examples,
            archive=sha(WORK / "calibrated_outputs.zip"),
            receipts=sha(WORK / "calibrated_readings.jsonl.gz"),
            calibration=sha(OUT / "calibration.json"),
        ),
    )
    print("Complete", n, "readings", flush=True)


if __name__ == "__main__":
    main()
