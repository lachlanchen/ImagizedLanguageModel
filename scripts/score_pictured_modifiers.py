"""Score reciprocal pictured requests against the frozen historical writer's actual stopped output."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch

from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from ilm.visual_lm.pictured_cues import PicturedCues
from ilm.visual_lm.dictionary_stream import strip
from scripts.audit_sourced_history import physical_reference
from scripts.test_calibrated_history import cohorts
from scripts.evaluate_page_inventory import infer, versions, png, asked
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load
from scripts.train_page_inventory import (
    MODEL as WRITER,
    OUT as OLD,
    TYPES,
    KEYS,
    sha,
    write_json,
    pixels,
    rows,
)
from scripts.train_pictured_modifiers import MODEL, requests
from scripts.author_pictured_modifiers import WORK, OUT
from scripts.train_sourced_history import STAGES


def family_panels():
    old = cohorts()
    used = {r["family"] for panel in old.values() for r in panel}
    for split in ("train", "development"):
        used.update(r["family"] for r in rows(split))
    rs = []
    nums = Counter()
    for r in sorted(
        rows("sealed"),
        key=lambda r: sha256(
            ("modifier-confirm|" + r["family"] + r["entry"]).encode()
        ).digest(),
    ):
        full = len(r["forms"]) == 3
        if r["family"] not in used and nums[full] < 8:
            rs.append(r)
            used.add(r["family"])
            nums[full] += 1
    assert nums == {True: 3, False: 8}, nums
    return {"fresh": rs, "retention": old["confirmation"]}


def group(lang, kind):
    return (6 if lang == "zh" else 0) + TYPES.index(kind)


def add(counter, name, yes):
    counter[name].update(n=1, correct=int(yes))


def main():
    dest = OUT / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    panel = json.loads((OUT / "qualified_questions.json").read_text())["pairs"]
    old = json.loads((OLD / "second_author.json").read_text())["questions"]
    fit = json.loads((OUT / "fit.json").read_text())
    bound = json.loads((WRITER / "inventory-cues.json").read_text())
    assert bound["weights"] == sha(WRITER / "inventory.safetensors") and bound[
        "bank"
    ] == sha(WRITER / "pictured_cues.npz")
    writer = load(WRITER / "inventory.safetensors")
    fragments = PicturedCues(WRITER / "pictured_cues.npz")
    cues = fragments.select(bound["indices"])
    readers = {"fragment": fragments}
    for mode, arm in fit["arms"].items():
        path = MODEL / (mode + ".npz")
        assert sha(path) == arm["sha256"]
        readers[mode] = ModifierReader.load(path)
    questions = list(
        dict.fromkeys(
            [q for pair in panel for _, q in pair["members"]]
            + [q for g in old.values() for qs in g.values() for q in qs]
        )
    )

    # Verify disjointness in the channel seen by the learner.
    @lru_cache(None)
    def optical_cell(c):
        return ink_ids(pixels(c))[0]

    training = {tuple(map(optical_cell, q)) for q in requests()}
    overlap = [q for q in questions if ink_ids(pixels(q)) in training]
    if overlap:
        raise ValueError(("Printed training collisions", overlap))
    predictions = {
        q: {m: reader.locate(pixels(q)) for m, reader in readers.items()}
        for q in questions
    }
    routes = defaultdict(Counter)
    diagnostics = defaultdict(Counter)
    for p in panel:
        l, t = p["lang"], p["kind"]
        (a, x), (b, y) = p["members"]
        a, b = group(l, a), group(l, b)
        for m in readers:
            i, s = predictions[x][m]
            j, v = predictions[y][m]
            u = s[a] - s[b]
            w = v[a] - v[b]
            reciprocal = u > 0 and w < 0
            assert (
                reciprocal == (abs((u + w) / 2) < (u - w) / 2)
                or min(abs(u), abs(w)) < 1e-9
            )
            both = i == a and j == b
            name = f"{m}/{l}/{t}"
            add(routes, name, both)
            diagnostics[name].update(
                n=1,
                strict_target_preference=int(reciprocal),
                both=int(both),
                outside_competitor=int(reciprocal and not both),
            )
    ledger = []
    pairs = defaultdict(Counter)
    retention = defaultdict(Counter)
    families = defaultdict(list)
    unique = set()
    examples = {}
    with ZipFile(WORK / "emissions.zip", "w", ZIP_DEFLATED) as z:

        def store(data):
            member = sha256(data).hexdigest() + ".png" if data else ""
            if data and member not in unique:
                z.writestr(member, data)
                unique.add(member)
            return member

        for cohort, entries in family_panels().items():
            for i, r in enumerate(entries):
                for version, order, vs in versions(i, r, entries, False):
                    page = png(
                        pack_page(
                            pixels(r["head"]),
                            [pixels(KEYS[k]) for k in order],
                            [vs[k] for k in order],
                        )
                    )
                    _, keys, vals = read_page(BytesIO(page))
                    pagefile = store(page)
                    actual = list(infer(writer, cues, keys, vals, False))
                    emitted = [
                        store(png(strip(y))) if len(y) else "" for y, trace in actual
                    ]
                    stopped = [trace[-1] == 0 for _, trace in actual]
                    fields = {
                        name: vs[k]
                        for k, name in enumerate(STAGES)
                        if vs[k] is not None
                    }
                    gold = [
                        physical_reference(l, k, fields, r["gloss"])[0]
                        for l in ("en", "zh")
                        for k in TYPES
                    ]
                    hits = [
                        [bool(stop and np.array_equal(y, g)) for g in gold]
                        for (y, _), stop in zip(actual, stopped, strict=True)
                    ]
                    row = dict(
                        head=r["head"],
                        entry=r["entry"],
                        family=r["family"],
                        cohort=cohort,
                        version=version,
                        page=pagefile,
                        emitted=emitted,
                        stopped=stopped,
                    )
                    ledger.append(row)
                    if cohort == "fresh":
                        for idx, p in enumerate(panel):
                            l, t = p["lang"], p["kind"]
                            (a, x), (b, y) = p["members"]
                            a, b = group(l, a), group(l, b)
                            distinguish = not np.array_equal(gold[a], gold[b])
                            for m in readers:
                                ia = predictions[x][m][0]
                                ib = predictions[y][m][0]
                                yes = hits[ia][a] and hits[ib][b]
                                key = f"{m}/{l}/{t}"
                                add(pairs, key + "/all", yes)
                                if distinguish:
                                    add(pairs, key + "/distinct", yes)
                                    if m == "ordered":
                                        tag = f"{l}-" + ("pass" if yes else "miss")
                                        if tag not in examples:
                                            examples[tag] = dict(
                                                row=len(ledger) - 1,
                                                pair=idx,
                                                requests=[x, y],
                                                predicted=[ia, ib],
                                                expected=[a, b],
                                                page=pagefile,
                                                answers=[emitted[ia], emitted[ib]],
                                                stopped=[stopped[ia], stopped[ib]],
                                                both_exact=yes,
                                            )
                    else:
                        for l, k, slot, q in asked(old, version, None):
                            wanted = group(l, k)
                            for m in readers:
                                yes = hits[predictions[q][m][0]][wanted]
                                key = f"{m}/{l}/"
                                if k in STAGES:
                                    add(
                                        retention,
                                        key + ("present" if k in fields else "absent"),
                                        yes,
                                    )
                                if version == "original":
                                    add(retention, key + k + "/original", yes)
                                if k == "full" and len(r["forms"]) == 3:
                                    families[key, r["family"], slot].append(yes)
    for (key, _, _), hits in families.items():
        assert len(hits) == 6
        add(retention, key + "full/six", all(hits))
    write_json(OUT / "pages.json", ledger)
    write_json(OUT / "routes.json", predictions)
    write_json(
        dest,
        dict(
            routes=routes,
            diagnostics=diagnostics,
            pairs=pairs,
            retention=retention,
            examples=examples,
            pages=len(ledger),
            unique_pngs=len(unique),
            physical_archive=sha(WORK / "emissions.zip"),
            page_receipt=sha(OUT / "pages.json"),
            route_receipt=sha(OUT / "routes.json"),
            weights=sha(OUT / "fit.json"),
            questions=sha(OUT / "qualified_questions.json"),
        ),
    )


if __name__ == "__main__":
    main()
