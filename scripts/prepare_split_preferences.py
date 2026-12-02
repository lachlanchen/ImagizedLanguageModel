"""Build optically aligned alternatives from the two original Wikipedia training archives."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.find_authored_split_pairs import DISCO, WIKI, WORK, digest
from scripts.natural_reason_data import runs
from scripts.qualify_authored_splits import ARMS, JOIN, PUBLIC, read
from scripts.train_discourse_twins import atomic

FILENAME = WORK / "pictured_alternatives.zip"


def verdicts():
    frozen = read(PUBLIC / "frozen_reviews.json")
    if digest(PUBLIC / "frozen_reviews.json") != read(PUBLIC / "result.json")["frozen"]:
        raise ValueError("Review binding changed")
    assessments = []
    for name, h in frozen.items():
        if digest(PUBLIC / name) != h:
            raise ValueError("Individual review changed")
        assessments.append({r["id"]: r["meaning"] and r["grammar"] for r in read(PUBLIC / name)})
    if len(assessments) != 2:
        raise ValueError("Two reviews required")
    result = {}
    for r in read(PUBLIC / "preparation.json")["selected"]:
        accepted = [a for a, v in r["choices"].items() if all(s[v["id"]] for s in assessments)]
        result[r["family"]] = accepted
    return result


def upstream_rows(path, member, prefix, locators):
    """Read the release in increasing byte order, checking each uncompressed row."""
    with ZipFile(path) as archive, archive.open(member) as stream:
        for r in sorted(locators, key=lambda row: row[prefix + "_offset"]):
            stream.seek(r[prefix + "_offset"])
            row = stream.read(r[prefix + "_bytes"])
            if sha256(row).hexdigest() != r[prefix + "_sha256"]:
                raise ValueError(f"Changed upstream row for family {r['family']}")
            yield r["family"], row.decode().rstrip("\r\n").split("\t")


def build(path):
    prep = read(PUBLIC / "preparation.json")
    result = read(PUBLIC / "result.json")
    if digest(PUBLIC / "preparation.json") != result["preparation"]:
        raise ValueError("Preparation changed")
    roster = PUBLIC / "candidates.jsonl.gz"
    if digest(roster) != prep["files"][roster.name] or digest(JOIN) != prep["join"]:
        raise ValueError("Source locators changed")
    for archive in (DISCO, WIKI):
        if digest(archive) != read(JOIN)["inputs"][archive.name]:
            raise ValueError(f"Release changed: {archive}")
    with gzip.open(roster, "rt") as stream:
        locators = [json.loads(line) for line in stream]
    disco = dict(upstream_rows(DISCO, "discofuse_v1/wikipedia/train.tsv", "disco", locators))
    wiki = dict(upstream_rows(WIKI, "train.tsv", "wiki", locators))
    grades = verdicts()
    glyphs = {}

    def encode(line):
        return [
            [glyphs.setdefault(w[i:i + 1024], len(glyphs)) for i in range(0, len(w), 1024)]
            for w in runs(line)
        ]

    rows = []
    for r in locators:
        family = r["family"]
        src, second, first_answer, second_answer, *_ = disco[family]
        other_src, revised = wiki[family]
        source = encode(src)
        if second.strip() or source != encode(other_src):
            raise ValueError(f"Input ink mismatch on {family}")
        answers = {a: [encode(line) for line in lines] for a, lines in
                   zip(ARMS, ([first_answer, second_answer], revised.split("<::::>")), strict=True)}
        if answers[ARMS[0]] == answers[ARMS[1]] or any(len(v) != 2 or not all(v) for v in answers.values()):
            raise ValueError(f"Distinct two-sentence answers required for {family}")
        rows.append(dict(family=family, source=source, **answers, accepted=grades.get(family),
                         reachable={a: r[a]["reachable"] for a in ARMS}))
    cells = np.frombuffer(b"".join(glyphs), dtype=np.uint8).reshape(-1, 32, 32)
    palette = BytesIO()
    np.save(palette, cells, allow_pickle=False)
    payload = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows)
    info = dict(families=len(rows), reviewed=len(grades), glyphs=len(cells), split="train",
                review_result=digest(PUBLIC / "result.json"), locators=digest(roster),
                rows_sha256=sha256(payload).hexdigest(), palette_sha256=sha256(palette.getvalue()).hexdigest())
    def write(temp):
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            for name, data in (("rows.jsonl", payload), ("glyphs.npy", palette.getvalue()),
                               ("manifest.json", json.dumps(info, indent=2))):
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, write)
    print(json.dumps(info, indent=2))


def examples(path, motor, *, paired_only=False, expanded=False):
    """Yield reviewed optical preferences, or just pairs that the writer can score both ways."""
    integration = read(PUBLIC / "writer_integration.json")
    if digest(path) != integration["archive_sha256"]:
        raise ValueError("Optical alternatives differ from the qualified archive")
    with ZipFile(path) as archive:
        info = json.loads(archive.read("manifest.json"))
        payload, palette = archive.read("rows.jsonl"), archive.read("glyphs.npy")
        if (info["review_result"] != digest(PUBLIC / "result.json") or
                sha256(payload).hexdigest() != info["rows_sha256"] or
                sha256(palette).hexdigest() != info["palette_sha256"]):
            raise ValueError("Corrupt optical alternatives")
        tiles = np.load(BytesIO(palette), allow_pickle=False)
    assessments = {}
    if expanded:
        from scripts.etym.export_reviewed_split_labels import records
        assessments = {r["family"]: r["accepted"] for r in records()}
    for r in map(json.loads, payload.splitlines()):
        if r["family"] in assessments:
            r["accepted"] = assessments[r["family"]]
        if r["accepted"] is None or len(r["accepted"]) != 1:
            continue
        winner = r["accepted"][0]
        if not r["reachable"][winner] or paired_only and not all(r["reachable"].values()):
            continue
        def ids(words):
            return [motor.read_word(b"".join(tiles[i].tobytes() for i in w)) for w in words]
        src = ids(r["source"])
        options = {a: (src, [ids(g) for g in r[a]]) for a in ARMS if r["reachable"][a]}
        yield r["family"], winner, options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FILENAME)
    build(parser.parse_args().output)
