"""Bind matched identical-ink reading specimens and count both single and multiple German wordings."""

from collections import Counter
from zipfile import ZipFile

from scripts import assess_visual_usage as a
from scripts.recount_tla_word_reading import rows
from scripts.reserve_tla_word_reading import OUT
from scripts.score_tla_word_reading import ARMS, RELEASE
from scripts.review_tla_translation import zip_bytes
from scripts.etym import tla_word_reading_data as data


def tabulate():
    result = a.read(OUT / "result.json")
    a.require(
        a.hashfile(RELEASE / "freeze.json") == result["freeze_sha256"],
        "Changed output release",
    )
    for name, h in result["files"].items():
        a.require(a.hashfile(OUT / name) == h, "Changed evaluation " + name)
    records = list(rows(OUT / "scores.jsonl.gz"))
    ranks = {r["id"]: i for i, r in enumerate(records)}
    pairs = sorted(
        rows(OUT / "contrast.jsonl.gz"), key=lambda p: tuple(ranks[w] for w in p["ids"])
    )
    raw_words = {
        w["id"]: w for c in rows(RELEASE / "emissions.jsonl.gz") for w in c["words"]
    }
    dictionary = data.dictionary()
    lookup = {}
    for arm in ARMS:
        counts = Counter()
        for r in records:
            rec = raw_words[r["id"]]["arms"][arm]
            if rec is None:
                continue
            attached = data.lookup(r["target"]["lemma_id"], dictionary)
            entry = rec["dictionary"]
            counts.update(
                dict(
                    positions=1,
                    attached_wording=int(bool(attached["wording"])),
                    displayed_wording=int(bool(entry and entry["wording"])),
                    correct_id_with_wording=int(
                        bool(
                            entry
                            and entry["wording"]
                            and r["arms"][arm]["lemma_id"] == r["target"]["lemma_id"]
                        )
                    ),
                )
            )
        lookup[arm] = counts
    example = {}
    members = {}
    with ZipFile(RELEASE / "pixels.zip") as z:
        for key, criterion in (
            ("first_both", lambda v: v == 2),
            ("first_not_both", lambda v: v < 2),
        ):
            pair = next(
                (p for p in pairs if criterion(p["correct_members"]["context"])), None
            )
            if not pair:
                example[key] = None
                continue
            cases = []
            for i, ident in enumerate(pair["ids"]):
                r = records[ranks[ident]]
                w = raw_words[ident]
                case = dict(r, words={arm: w["arms"][arm] for arm in ARMS}, members={})
                for role in ("source", "focal"):
                    name = f"{key}/{i+1}/{role}.png"
                    members[name] = z.read(r[role] + ".png")
                    case["members"][role] = name
                cases.append(case)
            a.require(
                cases[0]["focal"] == cases[1]["focal"]
                and cases[0]["source"] != cases[1]["source"],
                "Invalid contrast",
            )
            example[key] = dict(pair=pair, cases=cases)
    a.save(OUT / "contrast_specimens.zip", zip_bytes(members))
    a.save(
        OUT / "contrast_specimens.json",
        a.encode(
            dict(
                result_sha256=a.hashfile(OUT / "result.json"),
                examples=example,
                dictionary_wording=lookup,
                archive_sha256=a.hashfile(OUT / "contrast_specimens.zip"),
            )
        ),
    )
    for key, v in example.items():
        print(
            key,
            [
                (r["id"], r["target"]["lemma_id"], r["arms"]["context"]["lemma_id"])
                for r in v["cases"]
            ]
            if v
            else None,
        )
    print(lookup)


if __name__ == "__main__":
    tabulate()
