"""Recount the complete sixth arm from each archived image, route and original case."""

from collections import Counter, defaultdict
import gzip
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image

from scripts.evaluate_evidenced_origin import INK, OUT, WORK, assess, cases
from scripts.etym.dictionary_parts import sha
from scripts.train_dictionary_parts import write_json


def main():
    r = json.loads((OUT / "located_panel.json").read_text())
    assert r["archive"] == sha(WORK / "located_outputs.zip")
    assert r["readings"] == sha(WORK / "located_readings.jsonl.gz")
    groups, sets = defaultdict(Counter), defaultdict(list)
    unique = set()
    slots = {}
    count = 0
    with ZipFile(WORK / "located_outputs.zip") as bank, gzip.open(
        WORK / "located_readings.jsonl.gz", "rt"
    ) as log:
        for case, line in zip(cases(), log, strict=True):
            rec = json.loads(line)
            assert all(
                rec[k] == (list(v) if isinstance(v, tuple) else v)
                for k, v in case.items()
            )
            cue = r["routes"][case["question"]]
            assert cue == rec["located"]
            if rec["member"]:
                with Image.open(BytesIO(bank.read(rec["member"]))) as im:
                    gray = np.asarray(im.convert("L"))
                    assert np.array_equal(
                        (255 - gray).reshape(32, -1, 32).transpose(1, 0, 2),
                        INK(rec["actual"]),
                    )
                unique.add(rec["member"])
            else:
                assert rec["actual"] == ""
            values = assess(
                rec["actual"],
                rec["stopped"],
                tuple(rec["values"]),
                rec["kind"],
                rec["reference"],
            )
            assert values["faithful"] == rec["faithful"]
            key = "/".join(str(rec[k]) for k in ("panel", "lang", "kind", "variant"))
            groups[key].update(values)
            if rec["panel"] == "qualified":
                if rec["kind"] == "origin":
                    sets[rec["lang"], rec["index"]].append(values["faithful"])
                if rec["variant"] == "real":
                    slots[rec["lang"], rec["kind"], rec["form"]] = cue == rec["kind"]
            count += 1
        assert unique == set(bank.namelist())
    edits = defaultdict(Counter)
    for (lang, _), hits in sets.items():
        if len(hits) > 1:
            edits[str(lang)].update(n=1, correct=int(all(hits)))
    assert edits == r["edits"] and groups == r["groups"] and count == r["trials"]
    write_json(
        OUT / "located_panel_audit.json",
        dict(
            trials=count,
            pngs=len(unique),
            groups=len(groups),
            correct_intent_slots=sum(slots.values()),
            slots=len(slots),
            source=sha(OUT / "located_panel.json"),
        ),
    )


if __name__ == "__main__":
    main()
