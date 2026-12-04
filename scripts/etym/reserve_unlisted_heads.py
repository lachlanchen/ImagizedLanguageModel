"""Select the pre-registered unlisted families before accessing any publisher response."""

from collections import defaultdict
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from ilm import derivative_ink
from scripts.audit_derivative_head_exposure import old_index, word
from scripts.etym import affix_definition_data as data
from scripts.etym import prepare_affix_definitions as prep
from scripts.etym.qualify_derivative_novel_gloss import first_base_definitions

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/unlisted_head_cohort"
PRIVATE = ROOT / "artifacts/unlisted_head_cohort"
REG = ROOT / "references/unlisted_head_cohort_protocol.md"
CENSUS = PUBLIC.with_name("derivative_novel_gloss") / "local.json"


def rank(tag, *parts):
    return data.digest(prep.compact([tag, *parts]))


def run():
    data.check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    census = data.read(
        CENSUS, "ee9fe7fc7196e148006cf9f58f3d367feb0bc5904ff597961abea7b2fc0fca6b"
    )
    data.check(
        data.sha(REG)
        == "d9098e02fdabd804bd1ab2d5276c074aab4b6663cc0df81baee50c0e61dd0e3a",
        "Changed registration",
    )
    for file, pin in census["bindings"].items():
        data.check(data.sha(ROOT / file) == pin, "Changed census input: " + file)
    links = defaultdict(list)
    with gzip.open(prep.WIKI, "rb") as source:
        for i, line in enumerate(source, 1):
            r = json.loads(line)
            parts = r.get("morphemes", [])
            roles = [x["kind"] for x in parts]
            if roles == ["base", "suffix"]:
                base, affix = parts
            elif roles == ["prefix", "base"]:
                affix, base = parts
            else:
                continue
            key = prep.relation(r["word"], base["form"], affix["form"], affix["kind"])
            if key:
                links[key].append(
                    dict(row=i, etymology_number=r["etymology_number"], pos=r["pos"])
                )
    groups = prep.families(links)
    prior_text, prior_ink, _, _, _ = old_index()
    banned = {g for w, g in groups.items() if w in prior_text or word(w) in prior_ink}
    for s in ("fit", "dev", "test"):
        for r in data.train() if s == "fit" else data.inputs(s):
            data.check(
                groups[r["base"]] == groups[r["head"]] == r["group"],
                "Wrong original family",
            )
            banned.add(r["group"])
    indexed, usable = first_base_definitions()
    members = defaultdict(list)
    for k in links:
        h, b, _ = k
        if h not in indexed and b in usable and groups[h] not in banned:
            members[groups[h]].append(k)
    total = sum(map(len, members.values()))
    data.check(
        (len(members), total, len({k[0] for rows in members.values() for k in rows}))
        == (17426, 51291, 51272),
        "Family census mismatch",
    )
    pilot = census["selected_original_entry"]["group"]
    omitted = len(members.pop(pilot))
    selected = sorted(members, key=lambda g: (rank("unlisted-head-family-v1", g), g))[
        :48
    ]
    atlas = {
        tile.tobytes(): letter
        for tile, letter in zip(
            derivative_ink.atlas("primary"), derivative_ink.ALPHABET, strict=True
        )
    }
    cases = []
    locators = []
    raw = BytesIO()
    with ZipFile(raw, "w") as archive:
        for i, g in enumerate(selected):
            h, b, a = min(
                members[g], key=lambda k: (rank("unlisted-head-row-v1", g, *k), k)
            )
            png = derivative_ink.answer(h)
            with Image.open(BytesIO(png)) as im:
                pixels = np.asarray(im)
                data.check(
                    im.mode == "L"
                    and im.size == (16 * len(h), 24)
                    and "".join(
                        atlas[t.tobytes()]
                        for t in pixels.reshape(24, -1, 16).transpose(1, 0, 2)
                    )
                    == h,
                    "Inexact head PNG",
                )
            digest = data.digest(png)
            case = dict(
                rank=i,
                ordinal=i // 2,
                split=("dev", "test")[i % 2],
                id=rank("affix-definition-row-v1", h, b, a),
                group=g,
                source=digest,
                member=digest + ".png",
                group_rank_sha256=rank("unlisted-head-family-v1", g),
                row_rank_sha256=rank("unlisted-head-row-v1", g, h, b, a),
            )
            archive.writestr(ZipInfo(case["member"]), png)
            cases.append(case)
            locators.append(
                case
                | dict(
                    head=h,
                    base=b,
                    affix=a,
                    word_rows=links[h, b, a],
                    wordnet_base_first=indexed[b],
                )
            )
    data.check(
        len({r["source"] for r in cases}) == len({r["id"] for r in cases}) == 48,
        "Duplicate representative",
    )
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    blob = b"".join(prep.compact(x) + b"\n" for x in locators)
    prep.write(PRIVATE / "formation.jsonl", blob)
    prep.write(PUBLIC / "sources.zip", raw.getvalue())
    receipt = dict(
        protocol_sha256=data.sha(REG),
        census_sha256=data.sha(CENSUS),
        private_formation_sha256=data.digest(blob),
        pixels_sha256=data.digest(raw.getvalue()),
        selection_code_sha256=data.sha(Path(__file__)),
        codec_sha256=data.sha(Path(derivative_ink.__file__)),
        font_sha256=data.sha(Path(derivative_ink.FONTS["primary"])),
        pilot_component=pilot,
        pilot_triples_excluded=omitted,
        eligible_components_after_pilot=len(members),
        cases=cases,
        credit="English Wiktionary contributors via Kaikki/Wiktextract, CC BY-SA 4.0 and GFDL; Princeton WordNet 3.0 for base index.",
    )
    prep.write(
        PUBLIC / "reservation.json",
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(data.sha(PUBLIC / "reservation.json"), receipt["pixels_sha256"])


if __name__ == "__main__":
    run()
