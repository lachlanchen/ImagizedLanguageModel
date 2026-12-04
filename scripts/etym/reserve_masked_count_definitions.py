"""Freeze the next 48 graph-disjoint attested four-field pages before publisher retrieval."""

from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from ilm import derivative_ink as ink
from ilm.derivative_base_sense import read_base_sense
from scripts.audit_derivative_head_exposure import old_index, word
from scripts.etym import affix_definition_data as data
from scripts.etym import prepare_affix_definitions as prep
from scripts.etym import unlisted_head_data as prior
from scripts.etym.reserve_unlisted_heads import CENSUS, rank
from scripts.etym.qualify_derivative_novel_gloss import first_base_definitions

PUBLIC = data.PUBLIC.with_name("masked_count_definition_data")
REG = data.ROOT / "references/masked_count_definition_data_protocol.md"
CENSUS_SHA = "ee9fe7fc7196e148006cf9f58f3d367feb0bc5904ff597961abea7b2fc0fca6b"


def catalog():
    census = data.read(CENSUS, CENSUS_SHA)
    for name, pin in census["bindings"].items():
        data.check(
            data.sha(data.ROOT / name) == pin,
            "Changed morphology census input: " + name,
        )
    links = defaultdict(list)
    with gzip.open(prep.WIKI, "rb") as stream:
        for i, raw in enumerate(stream, 1):
            row = json.loads(raw)
            parts = row.get("morphemes", [])
            kinds = [p["kind"] for p in parts]
            if kinds == ["base", "suffix"]:
                base, affix = parts
            elif kinds == ["prefix", "base"]:
                affix, base = parts
            else:
                continue
            key = prep.relation(row["word"], base["form"], affix["form"], affix["kind"])
            if key:
                links[key].append(
                    dict(
                        row=i,
                        sha256=data.digest(raw),
                        pos=row["pos"],
                        etymology_number=row["etymology_number"],
                    )
                )
    groups = prep.families(links)
    previous_text, previous_ink, *_ = old_index()
    banned = {
        g for w, g in groups.items() if w in previous_text or word(w) in previous_ink
    }
    for stream in (data.train(), data.inputs("dev"), data.inputs("test")):
        for row in stream:
            data.check(
                groups[row["head"]] == groups[row["base"]] == row["group"],
                "Changed previous family",
            )
            banned.add(row["group"])
    index, usable = first_base_definitions()
    cohort = defaultdict(list)
    for key in links:
        head, base, _ = key
        if head not in index and base in usable and groups[head] not in banned:
            cohort[groups[head]].append(key)
    data.check(
        (
            len(cohort),
            sum(map(len, cohort.values())),
            len({k[0] for v in cohort.values() for k in v}),
        )
        == (17426, 51291, 51272),
        "Wrong admitted census",
    )
    pilot = census["selected_original_entry"]["group"]
    del cohort[pilot]
    return cohort, links, index, pilot


def run():
    data.check(len(os.sched_getaffinity(0)) == 1, "Use a single CPU")
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    cohort, links, index, pilot = catalog()
    groups = sorted(cohort, key=lambda g: (rank("unlisted-head-family-v1", g), g))
    original = data.read(prior.RESERVATION, prior.RESERVATION_SHA256)
    cases = []
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        stage = Path(tmp) / "source"
        stage.mkdir()
        bank = stage / "pixels.zip"
        with ZipFile(bank, "w") as archive:
            for i, g in enumerate(groups[:96]):
                head, base, affix = min(
                    cohort[g], key=lambda k: (rank("unlisted-head-row-v1", g, *k), k)
                )
                sid = rank("affix-definition-row-v1", head, base, affix)
                h = ink.answer(head)
                hd = data.digest(h)
                if i < 48:
                    prev = original["cases"][i]
                    data.check(
                        (i, g, sid, hd)
                        == (prev["rank"], prev["group"], prev["id"], prev["source"]),
                        "Previous selection differs",
                    )
                    continue
                gloss, base_address = read_base_sense(base)
                data.check(
                    tuple(index[base]) == (base_address["pos"], base_address["offset"]),
                    "Wrong base synset",
                )
                fields = dict(head=head, base=base, affix=affix, base_gloss=gloss)
                page = ink.source(**fields)
                data.check(
                    ink.read_source(page) == fields and ink.read_answer(h) == head,
                    "Native optical readback mismatch",
                )
                pd = data.digest(page)
                archive.writestr(ZipInfo(hd + ".png"), h)
                archive.writestr(ZipInfo(pd + ".png"), page)
                cases.append(
                    dict(
                        id=sid,
                        group=g,
                        split=("dev", "test")[i % 2],
                        rank=i,
                        ordinal=(i - 48) // 2,
                        source=pd,
                        head_png=hd,
                        **fields,
                        base_address=base_address,
                        word_rows=links[head, base, affix],
                        group_rank_sha256=rank("unlisted-head-family-v1", g),
                        row_rank_sha256=rank(
                            "unlisted-head-row-v1", g, head, base, affix
                        ),
                    )
                )
        data.check(
            len({r["id"] for r in cases}) == len({r["group"] for r in cases}) == 48,
            "Duplicate source",
        )
        data.check(
            {r["group"] for r in cases}.isdisjoint(
                {r["group"] for r in original["cases"]} | {pilot}
            ),
            "Earlier family repeated",
        )
        receipt = dict(
            cases=cases,
            pixels_sha256=data.sha(bank),
            families_after_pilot=len(cohort),
            census_sha256=CENSUS_SHA,
            previous_reservation_sha256=prior.RESERVATION_SHA256,
            verified_prior_representatives=48,
            pilot_component=pilot,
            bindings={
                str(p.relative_to(data.ROOT)): data.sha(p)
                for p in (
                    REG,
                    Path(__file__).resolve(),
                    prior.RESERVATION,
                    CENSUS,
                    prep.WIKI,
                    prep.WN,
                    data.ROOT / "scripts/etym/build_en.py",
                    Path(ink.__file__).resolve(),
                    data.ROOT / "ilm/derivative_base_sense.py",
                    data.PUBLIC / "WORDNET-LICENSE.txt",
                )
            },
            font_sha256=data.sha(Path(ink.FONTS["primary"])),
            credit="English Wiktionary contributors via Kaikki/Wiktextract, CC BY-SA 4.0 and GFDL. Princeton WordNet 3.0 supplies the base glosses under its original licence.",
        )
        (stage / "sources.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        stage.rename(PUBLIC)
    print(
        data.sha(PUBLIC / "sources.json"), data.sha(PUBLIC / "pixels.zip"), flush=True
    )


if __name__ == "__main__":
    run()
