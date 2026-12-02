"""Prepare a bitmap-verified masked English reading and join its frozen verdicts."""

from hashlib import sha256
import gzip
from io import BytesIO
import json
import sys
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.natural_reason import read_runs
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.evaluate_visual_clause_split import Readback
from scripts.fit_visual_spans import PUBLIC, DATA, ROOT
from scripts.natural_reason_data import runs
from scripts.train_discourse_twins import digest, save_json

OUT = PUBLIC / "english_review"
PLAN = ROOT / "references/visual_span_english_reading_protocol.md"


def strata():
    cases = json.loads((PUBLIC / "result.json").read_bytes())["cases"]
    exact = [
        c for c in cases if all(v["arms"]["flexible"]["exact"] for v in c["views"])
    ]
    if len(exact) != 42:
        raise ValueError("Changed frozen English cohort")
    return {"exact": exact, "consecutive": cases[64:96]}


def opaque(c):
    return sha256(
        ("visual-span-reading|" + c["views"][0]["source"]).encode()
    ).hexdigest()[:12]


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT / "panel.json").exists():
        raise FileExistsError(OUT / "panel.json")
    union = {r["id"]: r for group in strata().values() for r in group}
    with gzip.open(DATA / "train.locators.jsonl.gz", "rt") as loc:
        chosen = {}
        for line in loc:
            r = json.loads(line)
            if r[0] in union:
                chosen[r[0]] = r
            if len(chosen) == len(union):
                break
    rows = []
    with ZipFile(ROOT / "data/discofuse/wikipedia.zip") as raw, ZipFile(
        PUBLIC / "outputs.zip"
    ) as archive:
        with raw.open("discofuse_v1/wikipedia/train.tsv") as stream:
            for i, r in sorted(chosen.items()):
                stream.seek(r[2])
                blob = stream.read(r[3])
                if sha256(blob).hexdigest() != r[4]:
                    raise ValueError("Source offset mismatch")
                fields = blob.decode().rstrip("\r\n").split("\t")
                source = fields[0]
                view = union[i]["views"][0]
                with Image.open(BytesIO(archive.read(view["source"] + ".png"))) as img:
                    if sum(read_runs(img), []) != runs(source):
                        raise ValueError("Source text differs from its native image")
                answer = archive.read(view["arms"]["flexible"]["answer"] + ".png")
                words = read_answer(answer)
                decoded = Readback(
                    [{"text": source + " " + " ".join(fields[2:4])}]
                ).decode(words, source)
                if [runs(s) for s in decoded] != words:
                    raise ValueError("Answer words differ from native pixels")
                rows.append(dict(id=opaque(union[i]), source=source, answer=decoded))
    if len(rows) != len(union):
        raise ValueError("Missing selected rows")
    save_json(OUT / "panel.json", sorted(rows, key=lambda r: r["id"]))


def score(pinned):
    if (OUT / "result.json").exists() or digest(OUT / "verdicts.json") != pinned:
        raise ValueError("Changed or previously scored verdicts")
    rows = json.loads((OUT / "verdicts.json").read_bytes())
    votes = {r["id"]: r for r in rows}
    if len(rows) != len(votes) or set(votes) != {
        r["id"] for r in json.loads((OUT / "panel.json").read_bytes())
    }:
        raise ValueError("Incomplete readings")
    if any(
        not isinstance(r[k], bool) or not r["note"].strip()
        for r in rows
        for k in ("grammar", "meaning")
    ):
        raise ValueError("Verdict requires both axes and a note")
    counts = {}
    for k, cases in strata().items():
        vs = [votes[opaque(c)] for c in cases]
        counts[k] = dict(
            n=len(vs),
            grammar=sum(r["grammar"] for r in vs),
            meaning=sum(r["meaning"] for r in vs),
            both=sum(r["meaning"] and r["grammar"] for r in vs),
        )
    save_json(
        OUT / "result.json",
        dict(
            counts=counts,
            unique_readings=len(rows),
            verdicts=pinned,
            panel=digest(OUT / "panel.json"),
            protocol=digest(PLAN),
        ),
    )
    print(counts)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        raise SystemExit("Use prepare or score FROZEN_VERDICT_SHA256")
