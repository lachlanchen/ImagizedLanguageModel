"""Authenticate all historical passage emissions and mask the fixed 24-family panel."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image
from scripts.etym import prepare_duan_commentary as data
from scripts.etym import duan_historical_evidence as hist, duan_passage_lines as lines
from scripts import (
    write_historical_passage as cli,
    run_historical_passage_writer as producer,
)
from scripts.score_duan_glyph_writer import read_keys

RES = producer.RES
GEN = producer.WORK / "emission"
PUBLIC = data.ROOT / "references/evidence/classical_evidence_review"
PRIVATE = data.ROOT / "artifacts/classical_evidence_review"
RUBRIC = data.ROOT / "references/classical_evidence_ballot.md"
SOURCE_SEAL = "d00de3d9987da2c5b75306092c18fa4161c238056490f66432ba2a5e60fa8e57"
ROSTER_SEAL = "fea8801aceae8d3dd9dc4e77150172031a60a38dbd32809fbd4983b93fb79661"
SCHEMA = dict(
    support=[
        "direct",
        "inferred",
        "lemma_only",
        "contradicted",
        "insufficient",
        "no_claim",
    ],
    relation=["supported", "contradicted", "missing", "indeterminate"],
    complete=["yes", "no"],
    specific=["yes", "no"],
    wrong_topic=["yes", "no", "indeterminate"],
    other_unsupported=["yes", "no", "indeterminate"],
    attribution_error=["yes", "no", "indeterminate"],
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bind(p, h):
    check(data.hashfile(p) == h, f"Changed {p}")


def save(path, x):
    path.write_text(json.dumps(x, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def archived(z, k):
    raw = z.read(k + ".png")
    check(sha256(raw).hexdigest() == k, "Frozen PNG digest mismatch")
    return raw


def verify(expected):
    bind(GEN / "freeze.json", expected)
    bind(RES / "reservation.json", ROSTER_SEAL)
    seal = json.loads((GEN / "freeze.json").read_bytes())
    check(
        seal["bindings"] == producer.bindings(SOURCE_SEAL),
        "Changed source/model code bindings",
    )
    check(
        set(seal["files"]) == {"pixels.zip", "emissions.json"},
        "Unexpected freeze schema",
    )
    for n, h in seal["files"].items():
        bind(GEN / n, h)
    bind(cli.MODEL, seal["model_sha256"])
    bind(cli.MODEL.parent / "fit.json", seal["fit_sha256"])
    fit = json.loads((cli.MODEL.parent / "fit.json").read_bytes())
    bind(cli.MODEL.parent / "training.json.gz", fit["training_sha256"])
    em = json.loads((GEN / "emissions.json").read_bytes())
    check(
        em["bindings"] == seal["bindings"]
        and em["model_sha256"] == seal["model_sha256"]
        and em["pixels_sha256"] == seal["files"]["pixels.zip"],
        "Manifest identity mismatch",
    )
    roster = list(data.read_rows(RES / "sources.jsonl.gz"))
    cases = em["cases"]
    check(
        [r["id"] for r in cases] == [r["id"] for r in roster] and len(cases) == 128,
        "Incomplete reservation",
    )
    check(tuple(em["arms"]) == producer.ARMS, "Missing arm")
    wanted = {k for r in roster for k in r["headword"] + r["lemma"]}
    wanted.update(ch for r in cases for u in r["units"] for ch in u["text"])
    wanted.update(ch for forms in em["readbacks"].values() for ch in forms)
    codes, ink, *_ = data.make_palette([{"pairs": [("".join(sorted(wanted)), "")]}])
    chars = {c: sha256(ink[i]).hexdigest() for c, i in codes.items()}
    for key, forms in em["readbacks"].items():
        check(
            bool(forms) and all(chars[c] == key for c in forms),
            "Wrong output glyph reading",
        )
    fresh_source = hist.Evidence(r["headword"] for r in roster)
    pixels = {}
    pages = set()
    with ZipFile(GEN / "pixels.zip") as z:
        for j, (r, src) in enumerate(zip(cases, roster, strict=True)):
            donor = cases[(j + 1) % len(cases)]
            check(
                all(r[k] == src[k] for k in ("entry_id", "ordinal", "headword"))
                and (r["donor_id"], r["donor_page"]) == (donor["id"], donor["page"]),
                "Incorrect source or donor",
            )

            def native(key):
                if key not in pixels:
                    pixels[key] = read_keys(archived(z, key))
                return pixels[key]

            for column, txt, keys in [
                ("source", src["lemma"], src["source_keys"]),
                ("head", src["headword"], src["head_keys"]),
            ]:
                check(
                    native(r[column]) == tuple(keys) == tuple(chars[c] for c in txt),
                    "Wrong reserved source image",
                )
            field = native(r["field"])
            check(
                len(field) in (0, 2)
                and bool(field) == (r["field_status"] == "available"),
                "Field coverage mismatch",
            )
            with Image.open(BytesIO(archived(z, r["page"]))) as im:
                units, _ = cli.unpack(im)
            pages.add(r["page"])
            check(len(units) == len(r["units"]), "Source units differ from actual page")
            fresh_units, _, fresh_records, fresh_omissions = lines.lookup(
                fresh_source, src["headword"]
            )
            check(
                tuple((u.keys, u.join_next) for u in fresh_units)
                == tuple((u.keys, u.join_next) for u in units),
                "Independent historical headword lookup disagrees with pictured page",
            )
            check(
                json.loads(json.dumps(fresh_omissions)) == r["omissions"],
                "Omitted source lines differ",
            )
            for stored, replayed in zip(r["units"], fresh_records, strict=True):
                check(
                    all(
                        stored[k] == json.loads(json.dumps(v))
                        for k, v in replayed.items()
                    ),
                    "Source-unit provenance differs",
                )
            for u, original in zip(r["units"], units, strict=True):
                text = hist.visible(
                    lines.volume(u["file"])[u["line"] - 1][u["start"] : u["end"]]
                )[0]
                check(
                    text == u["text"]
                    and native(u["png"])
                    == original.keys
                    == tuple(u["keys"])
                    == tuple(chars[c] for c in text)
                    and u["join_next"] == original.join_next,
                    "Source unit, native pixels or edition mismatch",
                )
            check(set(r["arms"]) == set(producer.ARMS), "Incomplete arms")
            for arm, a in r["arms"].items():
                seq = native(a["png"])
                check(
                    seq == tuple(a["sequence"])
                    and all(k in em["readbacks"] for k in seq),
                    "Answer differs from readback",
                )
                if arm == "prior":
                    check(a["witness"] is None, "Unexpected prior attribution")
                    continue
                given = donor if arm == "exchanged" else r
                check(
                    a["witness"] == cli.attribute(a, given, archived(z, given["page"])),
                    "Attribution mismatch",
                )
                if a["interval"] is None:
                    check(
                        not seq and not a["quote"] and not given["units"],
                        "Incorrect empty response",
                    )
                else:
                    lo, hi = a["interval"]
                    check(0 <= lo < hi <= len(given["units"]), "Out-of-page citation")
                    q = tuple(k for u in given["units"][lo:hi] for k in u["keys"])
                    check(
                        tuple(a["quote"]) == q
                        and (arm not in ("bm25", "quote_only") or seq == q),
                        "Wrong quoted ink",
                    )
        members = {k + ".png" for k in pixels.keys() | pages}
        check(
            members == set(z.namelist()) and len(members) == len(z.namelist()),
            "Unused or duplicate archive member",
        )
    return cases, pixels, em["readbacks"], len(members)


def reading(keys, labels):
    return "".join(
        labels[k][0] if len(labels[k]) == 1 else "[" + "/".join(labels[k]) + "]"
        for k in keys
    )


def masked(expected, cases, pixels, labels):
    selected = json.loads((RES / "reservation.json").read_bytes())["panel_ids"]
    source = {r["id"]: r for r in data.read_rows(RES / "sources.jsonl.gz")}
    rows = {r["id"]: r for r in cases}
    cards = []
    seen = set()
    for ident in selected:
        r = rows[ident]
        units = [
            {k: u[k] for k in ("file", "line", "start", "end", "text", "png")}
            | {"id": f"U{i+1}"}
            for i, u in enumerate(r["units"])
        ]
        common = dict(
            headword=r["headword"],
            lemma=source[ident]["lemma"],
            head_png=r["head"],
            lemma_png=r["source"],
            original_evidence_png=r["page"],
            edition=r["edition"],
            units=units,
        )
        byanswer = defaultdict(list)
        for arm, a in r["arms"].items():
            byanswer[a["png"]].append(arm)
        for key, arms in byanswer.items():
            cards.append(
                (
                    common | dict(answer=reading(pixels[key], labels), answer_png=key),
                    ident,
                    arms,
                )
            )
            seen.add(key)
        seen.update([r["head"], r["source"], r["page"]] + [u["png"] for u in units])
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    final = PRIVATE / "assignment"
    if not final.exists():
        check(not (PUBLIC / "packets").exists(), "Restore original masked assignments")
        with TemporaryDirectory(dir=PRIVATE) as tmp:
            stage = Path(tmp) / "assigned"
            stage.mkdir()
            pub = stage / "packets"
            pub.mkdir()
            with ZipFile(GEN / "pixels.zip") as z, ZipFile(
                pub / "images.zip", "w"
            ) as out:
                for k in sorted(seen):
                    out.writestr(ZipInfo(k + ".png"), archived(z, k))
            meta = dict(
                images_sha256=data.hashfile(pub / "images.zip"),
                rubric_sha256=data.hashfile(RUBRIC),
                instructions="Judge each offered utterance against this original source page and particular lemma. A quotation can explain the lemma or concern a different sense. Cite U1, U2, etc. with the decisive wording, or an empty list when unavailable. PNG filenames are the supplied digest plus .png. The source is a typeset historical transcription. A blank means no answer or unavailable evidence. A bracketed reading denotes alternative characters with the same pictured ink.",
                rubric=RUBRIC.read_text(),
                allowed=SCHEMA,
            )
            for slot in ("A", "B"):
                key = {}
                panel = []
                for card, ident, arms in cards:
                    opaque = secrets.token_hex(12)
                    check(opaque not in key, "Opaque ID collision")
                    panel.append(card | dict(id=opaque))
                    key[opaque] = dict(id=ident, arms=arms)
                secrets.SystemRandom().shuffle(panel)
                packet = pub / f"packet_{slot}.json"
                save(packet, meta | dict(cards=panel))
                save(
                    stage / f"key_{slot}.json",
                    dict(
                        freeze=expected,
                        packet_sha256=data.hashfile(packet),
                        mapping=key,
                    ),
                )
            stage.rename(final)
    if not (PUBLIC / "packets").exists():
        with TemporaryDirectory(dir=PUBLIC) as tmp:
            stage = Path(tmp) / "packets"
            shutil.copytree(final / "packets", stage)
            stage.rename(PUBLIC / "packets")
    result = {}
    for slot in ("A", "B"):
        key = json.loads((final / f"key_{slot}.json").read_bytes())
        check(key["freeze"] == expected, "Wrong existing assignment")
        bind(PUBLIC / "packets" / f"packet_{slot}.json", key["packet_sha256"])
        result[slot] = key["packet_sha256"]
    bind(PUBLIC / "packets/images.zip", data.hashfile(final / "packets/images.zip"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    cases, pixels, labels, count = verify(args.freeze_sha256)
    print(
        json.dumps(
            dict(
                packets=masked(args.freeze_sha256, cases, pixels, labels),
                verified_pngs=count,
            ),
            indent=2,
        )
    )
