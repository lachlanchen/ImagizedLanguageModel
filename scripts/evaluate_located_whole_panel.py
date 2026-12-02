"""Run the frozen fragment-routed writer on every released bilingual origin request."""

from collections import Counter, defaultdict
import gzip
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip
from scripts.answer_with_located_request import located_question
from scripts.evaluate_evidenced_origin import (
    MODELS,
    INK,
    KEYS,
    OUT,
    WORK,
    assess,
    cases,
    load,
)
from scripts.etym.dictionary_parts import sha
from scripts.train_dictionary_parts import write_json


def main():
    result = OUT / "located_panel.json"
    if result.exists():
        raise FileExistsError(result)
    torch.set_num_threads(1)
    writer = load(MODELS / "supported_narrow.safetensors")
    panel = list(cases())
    routes = {
        q: located_question(INK(q)) for q in sorted({x["question"] for x in panel})
    }
    alphabet = set("".join(v for r in panel for v in r["values"]))
    alphabet.update("Not recorded.From (),.“”")
    # The grader reads the output pixels. Include every literal used by the trained writer.
    from scripts.train_pictured_origin_prose import records

    alphabet.update(c for r in records("train") for c in r["text"])
    glyphs = {INK(c).tobytes(): c for c in sorted(alphabet)}
    totals, edited = defaultdict(Counter), defaultdict(list)
    emitted, row_count = {}, 0
    with ZipFile(WORK / "located_outputs.zip", "w", ZIP_DEFLATED) as z, gzip.open(
        WORK / "located_readings.jsonl.gz", "wt"
    ) as log:
        for r in panel:
            cue, intent = routes[r["question"]]
            vals, order = r["values"], r["order"]
            identity = (r["index"], r["variant"], intent)
            if identity not in emitted:
                y, actions = writer.write(
                    cue, [INK(KEYS[i]) for i in order], [INK(vals[i]) for i in order]
                )
                text = "".join(glyphs[cell.tobytes()] for cell in y)
                assert not len(y) or np.array_equal(y, INK(text))
                member = ""
                if len(y):
                    member = f'{r["index"]:03}/{r["variant"]}/{intent}.png'
                    buf = BytesIO()
                    strip(y).save(buf, format="PNG")
                    z.writestr(member, buf.getvalue())
                emitted[identity] = (text, actions[-1] == 0, member)
            text, stop, member = emitted[identity]
            s = assess(text, stop, vals, r["kind"], r["reference"])
            key = "/".join(str(r[k]) for k in ("panel", "lang", "kind", "variant"))
            totals[key].update(s)
            if r["panel"] == "qualified" and r["kind"] == "origin":
                edited[r["lang"], r["index"]].append(s["faithful"])
            row_count += 1
            log.write(
                json.dumps(
                    dict(
                        **r,
                        located=intent,
                        member=member,
                        stopped=stop,
                        actual=text,
                        faithful=s["faithful"],
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    edits = defaultdict(Counter)
    for (lang, _), hits in edited.items():
        if len(hits) > 1:
            edits[str(lang)].update(n=1, correct=int(all(hits)))
    old = json.loads((OUT / "score.json").read_text())
    assert row_count == old["cases_per_arm"]
    write_json(
        result,
        dict(
            groups=totals,
            edits=edits,
            trials=row_count,
            distinct_emissions=len(emitted),
            routes={q: v[1] for q, v in routes.items()},
            archive=sha(WORK / "located_outputs.zip"),
            readings=sha(WORK / "located_readings.jsonl.gz"),
        ),
    )
    print(row_count, dict(edits))


if __name__ == "__main__":
    main()
