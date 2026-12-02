"""Recount both members of each request pair from archived page and reply pixels."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from ilm.visual_lm.dictionary_stream import read_strip, strip
from scripts.audit_history_routes import ink_reference
from scripts.evaluate_page_inventory import asked
from scripts.score_pictured_modifiers import (
    MODEL,
    OLD,
    OUT,
    WORK,
    STAGES,
    TYPES,
    KEYS,
    group,
    add,
    pixels,
    read_page,
    sha,
    write_json,
)


def main():
    result = json.loads((OUT / "result.json").read_text())
    prompt = json.loads((OUT / "qualified_questions.json").read_text())["pairs"]
    previous = json.loads((OLD / "second_author.json").read_text())["questions"]
    predictions = json.loads((OUT / "routes.json").read_text())
    ledger = json.loads((OUT / "pages.json").read_text())
    assert result["physical_archive"] == sha(WORK / "emissions.zip")
    assert result["page_receipt"] == sha(OUT / "pages.json") and result[
        "route_receipt"
    ] == sha(OUT / "routes.json")
    counts, retained, groups = (
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(list),
    )
    keys = {pixels(k).tobytes(): j for j, k in enumerate(KEYS)}
    total = 0
    flips = Counter()
    with ZipFile(WORK / "emissions.zip") as z:
        for member in z.namelist():
            assert member == sha256(z.read(member)).hexdigest() + ".png"

        @lru_cache(512)
        def ink(f):
            return read_strip(BytesIO(z.read(f))).tobytes() if f else b""

        for row_id, r in enumerate(ledger):
            _, labels, vals = read_page(BytesIO(z.read(r["page"])))
            fields = {
                keys[key.tobytes()]: v.tobytes()
                for key, v in zip(labels, vals, strict=True)
            }
            expected = [
                ink_reference(fields, lang, k) for lang in ("en", "zh") for k in TYPES
            ]

            def ok(idx, goal):
                return r["stopped"][idx] and ink(r["emitted"][idx]) == expected[goal]

            if r["cohort"] == "fresh":
                for n, p in enumerate(prompt):
                    l, t = p["lang"], p["kind"]
                    (a, x), (b, y) = p["members"]
                    a, b = group(l, a), group(l, b)
                    for mode in predictions[x]:
                        ia = predictions[x][mode][0]
                        ib = predictions[y][mode][0]
                        yes = ok(ia, a) and ok(ib, b)
                        key = f"{mode}/{l}/{t}"
                        add(counts, key + "/all", yes)
                        total += 2
                        if expected[a] != expected[b]:
                            add(counts, key + "/distinct", yes)
                            if r["emitted"][ia] != r["emitted"][ib]:
                                flips[key] += 1
            else:
                for l, k, s, q in asked(previous, r["version"], None):
                    for mode, (idx, _) in predictions[q].items():
                        key = f"{mode}/{l}/"
                        yes = ok(idx, group(l, k))
                        total += 1
                        if k in STAGES:
                            add(
                                retained,
                                key
                                + (
                                    "present" if STAGES.index(k) in fields else "absent"
                                ),
                                yes,
                            )
                        if r["version"] == "original":
                            add(retained, key + k + "/original", yes)
                        if k == "full":
                            groups[key, r["family"], s].append(yes)
        for (key, _, _), values in groups.items():
            if len(values) > 1:
                assert len(values) == 6
                add(retained, key + "full/six", all(values))
        for name, e in result["examples"].items():
            dest = MODEL / "examples" / name
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "page.png").write_bytes(z.read(e["page"]))
            for j, (q, ans) in enumerate(
                zip(e["requests"], e["answers"], strict=True), 1
            ):
                strip(pixels(q)).save(dest / f"question{j}.png")
                if ans:
                    (dest / f"answer{j}.png").write_bytes(z.read(ans))
            write_json(dest / "reading.json", e)
    assert result["pairs"] == counts and result["retention"] == retained
    old = json.loads((OLD / "calibrated_results.json").read_text())
    for l in ("en", "zh"):
        for k, path in [
            ("full/six", "edits"),
            ("full/original", "groups"),
            ("present", "groups"),
            ("absent", "groups"),
        ]:
            key = f"confirmation/inventory/calibrated/{l}"
            if k != "full/six":
                key += "/" + (k if k == "full/original" else "single/" + k)
            ref = old[path][key]
            got = retained[f"fragment/{l}/{k}"]
            assert (got["correct"], got["n"]) == (ref["exact"], ref["n"])
    cohorts = {
        c: {r["family"] for r in ledger if r["cohort"] == c}
        for c in ("fresh", "retention")
    }
    assert len(cohorts["fresh"]) == 11 and not cohorts["fresh"].intersection(
        cohorts["retention"]
    )
    write_json(
        OUT / "audit.json",
        dict(
            answer_comparisons=total,
            result=sha(OUT / "result.json"),
            archive=result["physical_archive"],
            groups=len(counts) + len(retained),
            distinct_pair_output_changes=flips,
            stopping="original writer decisions",
        ),
    )


if __name__ == "__main__":
    main()
