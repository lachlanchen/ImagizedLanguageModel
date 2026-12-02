"""Intervene on the visual question while keeping every source page and trained writer fixed."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from ilm.visual_lm.pictured_cues import PicturedCues
from ilm.visual_lm.dictionary_stream import read_strip, strip
from scripts.evaluate_page_inventory import infer, png
from scripts.train_page_inventory import (
    ROOT,
    WORK,
    OUT,
    MODEL,
    TYPES,
    KEYS,
    pixels,
    question_bank,
    sha,
    write_json,
)
from scripts.train_sourced_history import STAGES, target
from scripts.write_pictured_origin_prose import load
from scripts.write_lexical_clause import read_page


def main():
    dest = OUT / "routing.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    author = json.loads((OUT / "second_author.json").read_text())
    banks = {
        "original": json.loads((OUT / "questions.json").read_text()),
        "external": author["questions"],
    }
    cues = PicturedCues(MODEL / "pictured_cues.npz")
    words = {
        q
        for d in banks.values()
        for lang in d.values()
        for group in lang.values()
        for q in group
    }
    ink = {q: pixels(q) for q in sorted(words)}
    route = {q: cues.locate(x)[0] for q, x in ink.items()}
    known = {q for g in question_bank() for q in g}
    weights = {
        "prior": ROOT / "models/sourced_history/repeated.safetensors",
        **{a: MODEL / (a + ".safetensors") for a in ("matched", "inventory")},
    }
    writers = {a: load(p) for a, p in weights.items()}
    keys = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    summary, paired = defaultdict(Counter), defaultdict(dict)
    emissions, examples = set(), {}
    report = {}
    for bank, qs in banks.items():
        report[bank] = [
            dict(
                question=q,
                lang=l,
                requested=k,
                slot=j,
                chosen=route[q],
                correct=route[q] == 6 * int(l == "zh") + TYPES.index(k),
                training_match=q in known,
            )
            for l, g in qs.items()
            for k, items in g.items()
            for j, q in enumerate(items)
        ]
    with ZipFile(WORK / "routed.zip", "w", ZIP_DEFLATED) as out, gzip.open(
        WORK / "routed.jsonl.gz", "wt"
    ) as receipt:
        for cohort in ("development", "replication"):
            source = WORK / cohort
            r = json.loads((OUT / (cohort + ".json")).read_text())
            page_ids = {}
            with gzip.open(source / "predictions.jsonl.gz", "rt") as log:
                for line in log:
                    rec = json.loads(line)
                    if rec["arm"] == "prior":
                        page_ids[rec["index"], rec["version"]] = rec["page"]
            with ZipFile(source / "streams.zip") as pages:
                for (i, ver), page in page_ids.items():
                    row = r["entries"][i]
                    if row["example"]:
                        continue
                    blob = pages.read(page)
                    _, kk, vv = read_page(BytesIO(blob))
                    fields = {keys[k.tobytes()]: v for k, v in zip(kk, vv, strict=True)}
                    forms = {s: fields[a] for a, s in enumerate(STAGES) if a in fields}
                    masks = sum(1 << k for k in fields)
                    # Recover the original gloss directly as cells; source values do not enter question routing.

                    def reference(lang, kind):
                        pieces = target(int(lang == "zh"), TYPES.index(kind), masks)
                        return np.concatenate(
                            [
                                fields[p] if isinstance(p, int) else pixels(p)
                                for p in pieces
                            ]
                        )

                    for arm, net in writers.items():
                        ext = list(
                            dict.fromkeys(t["question"] for t in report["external"])
                        )
                        keys_for_write = cues.cues + [ink[q] for q in ext]
                        y = list(infer(net, keys_for_write, kk, vv, False))
                        paths = []

                        for cells, actions in y:
                            stop = actions[-1] == 0
                            image = png(strip(cells)) if len(cells) else b""
                            member = (
                                sha256(image).hexdigest() + ".png"
                                if image
                                else ""
                            )
                            if member and member not in emissions:
                                out.writestr(member, image)
                                emissions.add(member)
                            paths.append((cells, stop, member))
                        for bank, questions in report.items():
                            for prompt in questions:
                                lang, kind, j, q = (
                                    prompt[k]
                                    for k in ("lang", "requested", "slot", "question")
                                )
                                if (
                                    ver != "original"
                                    and kind != "full"
                                    and not (
                                        ver.startswith("missing-") and kind in STAGES
                                    )
                                ):
                                    continue
                                expected = reference(lang, kind)
                                by = {
                                    "fragment": route[q],
                                    "intended": int(lang == "zh") * 6
                                    + TYPES.index(kind),
                                }
                                if bank == "external":
                                    by["direct"] = len(cues.cues) + ext.index(q)
                                for mode, pos in by.items():
                                    actual, stop, member = paths[pos]
                                    ok = bool(stop and np.array_equal(actual, expected))
                                    prefix = "/".join((cohort, bank, arm, mode, lang))
                                    names = [prefix + "/" + kind + "/" + ver]
                                    if kind in STAGES:
                                        available = kind in forms
                                        names.append(
                                            prefix
                                            + "/single/"
                                            + ("present" if available else "absent")
                                        )
                                    for name in names:
                                        summary[name].update(
                                            n=1, exact=int(ok), stopped=int(stop)
                                        )
                                    if kind == "full" and len(row["stages"]) == 3:
                                        paired[prefix, i, j][ver] = ok
                                    rec = dict(
                                        cohort=cohort,
                                        index=i,
                                        page=page,
                                        version=ver,
                                        bank=bank,
                                        lang=lang,
                                        kind=kind,
                                        slot=j,
                                        arm=arm,
                                        mode=mode,
                                        expected_cue=by["intended"],
                                        chosen=pos,
                                        stopped=stop,
                                        exact=ok,
                                        member=member,
                                    )
                                    receipt.write(json.dumps(rec) + "\n")
                                    if (cohort, bank, arm, mode, lang) == (
                                        "replication",
                                        "external",
                                        "inventory",
                                        "fragment",
                                        "en",
                                    ) and ver == "original":
                                        tag = "routed-" + ("pass" if ok else "miss")
                                        if tag not in examples:
                                            examples[tag] = dict(
                                                rec, prompt=q, head=row["head"]
                                            )
                                            d = MODEL / "examples" / tag
                                            d.mkdir(parents=True, exist_ok=True)
                                            (d / "question.png").write_bytes(
                                                png(strip(ink[q]))
                                            )
                                            (d / "page.png").write_bytes(blob)
                                            if member:
                                                (d / "answer.png").write_bytes(
                                                    out.read(member)
                                                )
                                            # Re-run the public single-question path.
                                            ci, _ = cues.locate(
                                                read_strip(d / "question.png")
                                            )
                                            pred, trace = net.write(
                                                cues.cues[ci], kk, vv
                                            )
                                            assert (
                                                np.array_equal(pred, actual)
                                                and (trace[-1] == 0) == stop
                                            )
    edits = defaultdict(Counter)
    for (p, _, _), g in paired.items():
        assert len(g) == 6
        edits[p].update(n=1, exact=int(all(g.values())))
    write_json(
        dest,
        dict(
            scores=summary,
            edits=edits,
            prompts=report,
            examples=examples,
            archive=sha(WORK / "routed.zip"),
            records=sha(WORK / "routed.jsonl.gz"),
            unique_pngs=len(emissions),
            weights={a: sha(w) for a, w in weights.items()},
            cue_bank=sha(MODEL / "pictured_cues.npz"),
            author=sha(OUT / "second_author.json"),
        ),
    )
    print("Finished", len(emissions), "images", flush=True)


if __name__ == "__main__":
    main()
