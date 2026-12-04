"""Independently identify original family ranks 48–95 and reconstruct the attested pages."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.audit_derivative_head_exposure import glyph
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)
from scripts.score_derivative_heads import EXPOSURE_ROWS, EXP, WORDNET, first_senses
from scripts.verify_unlisted_head_selection import CENSUS, formations, rank

EVID = Path("references/evidence")
ROOT = EVID / "masked_count_definition_data"
OUT = EVID / "masked_count_definition_assessment"
PROTOCOL = Path("references/masked_count_definition_assessment_protocol.md")
REG = "8830d8bd975ac6dc4774b1be6ec83586e0393a67cd34b745fdedbf03f6252e68"


def fresh():
    require(
        file_sha(CENSUS)
        == "ee9fe7fc7196e148006cf9f58f3d367feb0bc5904ff597961abea7b2fc0fca6b"
        and file_sha(EXP / "rows.jsonl.gz") == EXPOSURE_ROWS,
        "Source inventory changed",
    )
    triples, groups = formations()
    prior = read(Path("artifacts/word_graph_v1/corpus.json"))["triples"]
    forms = {
        x[k] for x in prior for k in ("head", "target") if not x[k].startswith("@ink/")
    }
    grids = {tuple(map(glyph, w)) for w in forms}
    excluded = {
        g for w, g in groups.items() if w in forms or tuple(map(glyph, w)) in grids
    }
    excluded.update(r["group"] for r in read_rows(EXP / "rows.jsonl.gz"))
    excluded.update(r["group"] for r in data.train())
    with ZipFile(WORDNET) as archive:
        names = {
            line.split(None, 1)[0].decode("ascii")
            for pos in ("noun", "verb", "adj", "adv")
            for line in archive.read("wordnet/index." + pos).splitlines()
            if line and not line.startswith(b" ")
        }
    eligible = [
        t
        for t in triples
        if groups[t[0]] not in excluded and t[0] not in names and t[1] in names
    ]
    senses = first_senses({base for _, base, _ in eligible})
    families = defaultdict(list)
    for t in eligible:
        gloss = senses[t[1]]["text"]
        if gloss and all(32 <= ord(c) <= 126 for c in gloss):
            families[groups[t[0]]].append(t)
    require(
        len(families) == 17426 and sum(map(len, families.values())) == 51291,
        "Original enrollment differs",
    )
    del families[groups["termagantly"]]
    ordered = sorted(families, key=lambda g: (rank("unlisted-head-family-v1", g), g))
    old = read(EVID / "unlisted_head_assessment/selection.json")["ordered_cases"]
    require(ordered[:48] == [r["group"] for r in old], "Previous 48 differ")
    for i, g in enumerate(ordered[48:96], 48):
        t = min(families[g], key=lambda t: (rank("unlisted-head-row-v1", g, *t), t))
        h, b, a = t
        r = dict(
            id=rank("affix-definition-row-v1", *t),
            group=g,
            split=("dev", "test")[i % 2],
            rank=i,
            ordinal=(i - 48) // 2,
            head=h,
            base=b,
            affix=a,
            base_gloss=senses[b]["text"],
        )
        yield r


def reserve(pin):
    receipt = ROOT / "sources.json"
    require(
        file_sha(receipt) == pin and file_sha(PROTOCOL) == REG,
        "Source or registration changed",
    )
    src = read(receipt)
    require(
        file_sha(ROOT / "pixels.zip") == src["pixels_sha256"], "Original images changed"
    )
    cases = []
    with ZipFile(ROOT / "pixels.zip") as z:
        members = set()
        for ours, theirs in zip(fresh(), src["cases"], strict=True):
            require(
                all(ours[k] == theirs[k] for k in ours),
                "Independent family or representative disagrees",
            )
            raw = source_bytes(ours)
            head = ink.answer(ours["head"])
            for payload, k in ((raw, "source"), (head, "head_png")):
                digest = sha(payload)
                require(
                    theirs[k] == digest and z.read(digest + ".png") == payload,
                    "Different source ink",
                )
                members.add(digest + ".png")
            require(
                ink.read_source(raw) == {k: ours[k] for k in FIELDS},
                "Page readback failed",
            )
            cases.append(
                {
                    k: theirs[k]
                    for k in (
                        "id",
                        "group",
                        "rank",
                        "ordinal",
                        "split",
                        "source",
                        "head_png",
                    )
                }
            )
        require(
            len(members) == len(z.namelist()) and members == set(z.namelist()),
            "Unexpected source member",
        )
    require(
        len(cases) == 48 and len({r["group"] for r in cases}) == 48, "Family reused"
    )
    result = dict(
        sources_sha256=pin,
        pixels_sha256=src["pixels_sha256"],
        protocol_sha256=REG,
        census=file_sha(CENSUS),
        cases=cases,
        verifier_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "reservation.json", encode(result))
    print(file_sha(OUT / "reservation.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources_sha256")
    reserve(p.parse_args().sources_sha256)
