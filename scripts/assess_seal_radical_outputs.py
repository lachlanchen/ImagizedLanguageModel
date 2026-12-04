"""Authenticate all native outputs before joining Xu's entries and making the new panel."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_seal_gloss_data as data
from scripts.reserve_seal_radical_assessment import DATA, OUT, PROTOCOL, SPLITS
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows, sha
from scripts.score_seal_gloss_cost import literal
from scripts.score_visual_derivative import zipped_rows
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss

NATIVE = OUT.with_name("seal_radical_reading")
PANEL = OUT / "reservation.json"
PIN = "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98"
FIT = Path("models/seal_radical_writer/fit.json")
ARMS = ("radical", "direct", "nearest", "prior")
PRIVATE = Path("artifacts/seal_radical_readings")
OLD_NATIVE = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
OLD_QWEN = "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f"


def authenticate(pin):
    required = {
        s + "." + f for s in SPLITS for f in ("pixels.zip", "emissions.jsonl.gz")
    }
    require(file_sha(PANEL) == PIN, "Changed panel")
    seal = data.verify_release(
        NATIVE / "freeze.json",
        pin,
        required,
        [p.resolve() for p in (PANEL, PROTOCOL, DATA / "preparation.json", FIT)],
    )
    all_rows = []
    pixels = defaultdict(set)
    files = defaultdict(set)
    ink = Path("models/seal_gloss_ink")
    manifest = read(ink / "manifest.json")
    require(
        file_sha(ink / "glyphs.json") == manifest["files"]["glyphs.json"],
        "Changed character-to-tile correspondence",
    )
    char_keys = {v["char"]: v["key"] for v in read(ink / "glyphs.json")}
    aliases = defaultdict(set)
    for c, k in char_keys.items():
        aliases[k].add(c)
    used_aliases = defaultdict(set)
    decoded = {}
    with data.crop_archive() as original:
        for split in SPLITS:
            rows = read_rows(NATIVE / (split + ".emissions.jsonl.gz"))
            with ZipFile(NATIVE / (split + ".pixels.zip")) as z:
                require(
                    len(z.namelist()) == len(set(z.namelist())), "Duplicate ZIP member"
                )
                bank = {}
                for name in z.namelist():
                    blob = z.read(name)
                    require(
                        name in (sha(blob) + ".jpg", sha(blob) + ".png"),
                        "Unbound JPEG/PNG",
                    )
                    bank[name] = blob
                for src, row in zip(data.inputs(split), rows, strict=True):
                    require(
                        all(
                            src[k] == row[k] for k in ("id", "group", "source", "split")
                        )
                        and bank[src["source"] + ".jpg"] == original(src["id"])
                        and set(row["arms"]) == set(ARMS)
                        and "radical_top1" in row,
                        "Missing or different source/arm",
                    )
                    for arm, v in row["arms"].items():
                        require(
                            isinstance(v["gloss"], str) and isinstance(v["stop"], str),
                            "Malformed answer",
                        )
                        if v["png"] is None:
                            continue
                        raw = bank[v["png"] + ".png"]
                        if v["png"] not in decoded:
                            with Image.open(BytesIO(raw)) as im:
                                require(
                                    im.mode == "L"
                                    and im.height == 32
                                    and im.width % 32 == 0,
                                    "Invalid native output cell dimensions",
                                )
                                surface = sha(
                                    encode([im.width, im.height]) + im.tobytes()
                                )
                                cells = [
                                    sha(
                                        im.crop((x, 0, x + 32, 32))
                                        .tobytes()
                                        .translate(bytes(range(255, -1, -1)))
                                    )
                                    for x in range(0, im.width, 32)
                                ]
                            decoded[v["png"]] = surface, cells
                        surface, cells = decoded[v["png"]]
                        require(
                            cells == [char_keys.get(c) for c in v["gloss"]],
                            "Pixel cells do not encode their reported gloss",
                        )
                        for k in cells:
                            if len(aliases[k]) > 1:
                                used_aliases[k].update(aliases[k])
                        files[v["png"]].add(v["gloss"])
                        pixels[surface].add(v["gloss"])
                    all_rows.append(row)
    require(
        len(all_rows) == len({r["id"] for r in all_rows}) == 1386,
        "Incomplete joint release",
    )
    return (
        seal,
        all_rows,
        dict(
            unique_surface_count=len(pixels),
            glyph_ledger_sha256=manifest["files"]["glyphs.json"],
            emitted_tile_aliases={k: sorted(v) for k, v in used_aliases.items()},
            same_encoding_multiple_text={
                k: sorted(v) for k, v in files.items() if len(v) > 1
            },
            same_pixels_multiple_text={
                k: sorted(v) for k, v in pixels.items() if len(v) > 1
            },
        ),
    )


def paired(rows, a, b, field, intervals=False):
    cells = Counter((r["arms"][a][field], r["arms"][b][field]) for r in rows)
    n = len(rows)
    result = dict(
        first=a,
        second=b,
        both=cells[True, True],
        gain=cells[True, False],
        loss=cells[False, True],
        neither=cells[False, False],
        difference=(cells[True, False] - cells[False, True]) / n,
    )
    if intervals:
        ordered = sorted(rows, key=lambda r: r["group"].encode())
        require(len({r["group"] for r in ordered}) == n, "Duplicated panel family")
        d = np.array(
            [int(r["arms"][a][field]) - int(r["arms"][b][field]) for r in ordered]
        )
        ix = np.random.Generator(np.random.PCG64(20261219)).integers(n, size=(10000, n))
        result["interval"] = np.percentile(d[ix].mean(1), [2.5, 97.5]).tolist()
    return result


def numerical(pin):
    seal, raw, collisions = authenticate(pin)
    refs = {
        r["id"]: r
        for split in SPLITS
        for r in data.references(
            split,
            freeze_path=data.NATIVE / "freeze.json",
            freeze_sha256=OLD_NATIVE,
            supplemental_path=OUT.with_name("seal_gloss_qwen") / "freeze.json",
            supplemental_sha256=OLD_QWEN,
        )
    }
    require(set(refs) == {r["id"] for r in raw}, "Reference coverage differs")
    entries = {r["id"]: r for r in data.codh.xu_entries()}
    fit = list(data.train())
    known = {r["gloss"] for r in fit}
    radicals = {r["radical"] for r in fit}
    reservation = {r["id"]: r for r in read(PANEL)["cases"]}
    rows = []
    for row in raw:
        g = refs[row["id"]]
        xu = entries[g["xu_id"]]
        require(
            xu["char"] == g["head"]
            and xu["text"] == g["text"]
            and xu["radical"] == g["radical"]
            and compact_gloss(xu["text"]) == g["gloss"],
            "Detached Xu label",
        )
        seen = row["id"] in reservation
        if seen:
            require(
                all(
                    reservation[row["id"]][k] == row[k]
                    for k in ("source", "group", "split")
                ),
                "Wrong selected family",
            )
        arms = {}
        for a, v in row["arms"].items():
            txt = v["gloss"]
            arms[a] = dict(
                answer=txt,
                png=v["png"],
                stop=v["stop"],
                exact=v["stop"] == "complete" and literal(txt) == g["gloss"],
                wording_seen_in_fit=literal(txt) in known,
            )
        rows.append(
            dict(
                id=row["id"],
                group=row["group"],
                source=row["source"],
                split=row["split"],
                ordinal=reservation[row["id"]]["ordinal"] if seen else None,
                head=g["head"],
                xu_id=xu["id"],
                opening=g["gloss"],
                gold_radical=g["radical"],
                radical_top1=row["radical_top1"],
                radical_correct=row["radical_top1"] == g["radical"],
                target_seen_in_fit=g["gloss"] in known,
                radical_seen_in_fit=g["radical"] in radicals,
                arms=arms,
            )
        )
    by_split = {}
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        groups = {}
        for a in ARMS:
            groups[a] = dict(
                exact=sum(r["arms"][a]["exact"] for r in subset),
                stops=Counter(r["arms"][a]["stop"] for r in subset),
                missing_png=sum(r["arms"][a]["png"] is None for r in subset),
                new_outputs=sum(
                    not r["arms"][a]["wording_seen_in_fit"] for r in subset
                ),
                exact_with_correct_radical=sum(
                    r["radical_correct"] and r["arms"][a]["exact"] for r in subset
                ),
                exact_by_target={
                    key: dict(n=len(st), correct=sum(r["arms"][a]["exact"] for r in st))
                    for key, st in (
                        ("seen", [r for r in subset if r["target_seen_in_fit"]]),
                        ("unseen", [r for r in subset if not r["target_seen_in_fit"]]),
                    )
                },
            )
        by_split[split] = dict(
            n=len(subset),
            top1_radical=sum(r["radical_correct"] for r in subset),
            unseen_radical=sum(not r["radical_seen_in_fit"] for r in subset),
            arms=groups,
            paired={
                a + "__" + b: paired(subset, a, b, "exact")
                for a, b in combinations(ARMS, 2)
            },
        )
    save(OUT / "exact.jsonl.gz", zipped_rows(rows))
    save(
        OUT / "numerical.json",
        encode(
            dict(
                native=pin,
                reservation=PIN,
                fit=seal["bindings"][str(FIT)],
                exact=file_sha(OUT / "exact.jsonl.gz"),
                collisions=collisions,
                splits=by_split,
            )
        ),
    )
    # Keep all panel cases in reserved order, including identical answers.
    selected = sorted(
        (r for r in rows if r["ordinal"] is not None),
        key=lambda r: (r["split"], r["ordinal"]),
    )
    require([r["id"] for r in selected] == list(reservation), "Wrong panel order")
    for r in selected:
        xu = entries[r["xu_id"]]
        r.update(
            xu_text=xu["text"], variants=xu.get("variants", []), fanqie=xu.get("fanqie")
        )
    save(PRIVATE / "keys/rows.jsonl.gz", zipped_rows(selected))
    print(file_sha(OUT / "numerical.json"), by_split)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native_sha256")
    numerical(p.parse_args().native_sha256)
