"""Test selecting one named specimen against requesting them all as examples."""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
from itertools import permutations
import json
from zipfile import ZipFile

import torch
from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.audit_history_routes import ink_reference
from scripts.author_shared_stage_requests import NAMES, OUT as LAST
from scripts.author_pictured_modifiers import OUT as BEFORE, WORK as BEFORE_WORK
from scripts.evaluate_page_inventory import asked, png
from scripts.score_pictured_modifiers import group, add
from scripts.train_named_example_history import DEST, OUT, training_rows
from scripts.train_page_inventory import (
    TYPES,
    KEYS,
    OUT as INVENTORY,
    MODEL as WRITER,
    pixels,
    sha,
    write_json,
)
from scripts.train_shared_stage_reader import DEST as SHARED
from scripts.train_sourced_history import STAGES
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load


def read(p):
    return json.loads(p.read_text())


def reserve(author):
    dest = OUT / "panel.json"
    if dest.exists():
        raise FileExistsError(dest)

    @lru_cache(None)
    def glyph(c):
        return ink_ids(pixels(c))[0]

    seen = {
        tuple(map(glyph, q)) for named in (True, False) for q, _ in training_rows(named)
    }
    for q in read(LAST / "predictions.json")["scores"]:
        seen.add(tuple(map(glyph, q)))
    for rows in read(LAST / "independent_scores.json")["outputs"].values():
        seen.update(tuple(map(glyph, r["question"])) for r in rows)
    frames = []
    unavailable = []
    for lang, names in NAMES.items():
        for kind in ("pairs", "list", "reverse"):
            for f, entry in enumerate(author[lang][kind]):
                branches = (
                    [(entry["all"], "full"), (entry["one"], "X" if f % 2 == 0 else "Y")]
                    if kind == "pairs"
                    else [(entry, kind)]
                )
                candidates = []
                for a, b in permutations(range(3), 2):
                    items = []
                    for s, t in branches:
                        if s.count("X") != 1 or s.count("Y") != 1:
                            raise ValueError((lang, f, kind, s))
                        q = s.replace("X", names[a]).replace("Y", names[b])
                        items.append(
                            [STAGES[a] if t == "X" else STAGES[b] if t == "Y" else t, q]
                        )
                    candidates.append(items)
                codes = {
                    tuple(map(glyph, q))
                    for assignment in candidates
                    for _, q in assignment
                }
                if not codes.isdisjoint(seen):
                    unavailable.append(
                        [lang, kind, f, "overlaps an earlier pictured question"]
                    )
                    continue
                if len(codes) != 6 * len(branches):
                    raise ValueError("Overlapping assignments within a frame")
                seen.update(codes)
                frames.append(
                    dict(lang=lang, kind=kind, frame=f, assignments=candidates)
                )
    write_json(
        dest,
        dict(
            frames=frames, unavailable=unavailable, author_sha=sha(OUT / "author.json")
        ),
    )


def main():
    dest = OUT / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    panel = read(OUT / "panel.json")["frames"]
    fit = read(OUT / "fit.json")
    prior = read(LAST / "independent_scores.json")
    reader = PicturedCues(WRITER / "pictured_cues.npz")
    models = {
        "fragments": reader,
        "previous": ModifierReader.load(SHARED / "shared-stage.npz"),
    }
    for arm, meta in fit["arms"].items():
        path = DEST / (arm + ".npz")
        assert sha(path) == meta["sha256"]
        models[arm] = ModifierReader.load(path)
    binding = read(WRITER / "inventory-cues.json")
    assert binding["weights"] == sha(WRITER / "inventory.safetensors") and binding[
        "bank"
    ] == sha(WRITER / "pictured_cues.npz")
    writer = load(WRITER / "inventory.safetensors")
    cues = reader.select(binding["indices"])
    decisions = {}

    def pred(q):
        if q not in decisions:
            cells = pixels(q)
            decisions[q] = {k: m.locate(cells)[0] for k, m in models.items()}
        return decisions[q]

    routes = defaultdict(Counter)
    physical = defaultdict(Counter)
    retained = defaultdict(Counter)
    for f in panel:
        l, k = f["lang"], f["kind"]
        for m in models:
            hits = [
                all(pred(q)[m] == group(l, t) for t, q in items)
                for items in f["assignments"]
            ]
            add(routes, f"{m}/{l}/{k}/frame", all(hits))
            for hit in hits:
                add(routes, f"{m}/{l}/{k}/assignment", hit)
    for family, items in prior["outputs"].items():
        lang, kind, _ = family.split("/")
        for m in models:
            hits = [pred(r["question"])[m] == r["wanted"] for r in items]
            add(
                retained,
                f"{m}/{lang}/common-" + ("full" if kind == "history" else "selection"),
                all(hits),
            )
    previous = read(INVENTORY / "second_author.json")["questions"]
    cases = read(BEFORE / "pages.json")
    archive = BEFORE_WORK / "emissions.zip"
    assert sha(archive) == read(BEFORE / "result.json")["physical_archive"]
    keys = {pixels(label).tobytes(): k for k, label in enumerate(KEYS)}

    def page(p):
        _, labels, vals = read_page(BytesIO(p))
        return (
            labels,
            vals,
            {keys[k.tobytes()]: v.tobytes() for k, v in zip(labels, vals, strict=True)},
        )

    groups = defaultdict(list)
    samples = {}
    comparisons = 0
    with ZipFile(archive) as z:

        @lru_cache(512)
        def ink(member):
            return read_strip(BytesIO(z.read(member))).tobytes() if member else b""

        for r in cases:
            p = z.read(r["page"])
            keys0, vals, fields = page(p)
            expected = {
                group(l, t): ink_reference(fields, l, t)
                for l in ("en", "zh")
                for t in TYPES
            }
            emitted = [ink(f) for f in r["emitted"]]

            def exact(q, m, g):
                nonlocal comparisons
                comparisons += 1
                ix = pred(q)[m]
                return r["stopped"][ix] and emitted[ix] == expected[g]

            if r["cohort"] == "retention":
                for l, t, slot, q in asked(previous, r["version"], None):
                    for m in models:
                        hit = exact(q, m, group(l, t))
                        if t in STAGES:
                            add(
                                retained,
                                f"{m}/{l}/"
                                + (
                                    "present" if STAGES.index(t) in fields else "absent"
                                ),
                                hit,
                            )
                        if t == "full":
                            groups[m, l, r["family"], slot].append(hit)
                continue
            for f in panel:
                l, k = f["lang"], f["kind"]
                for items in f["assignments"]:
                    if (
                        len(items) == 2
                        and expected[group(l, items[0][0])]
                        == expected[group(l, items[1][0])]
                    ):
                        continue
                    yes = {}
                    for m in models:
                        checks = [exact(q, m, group(l, t)) for t, q in items]
                        yes[m] = all(checks)
                        add(physical, f"{m}/{l}/{k}", yes[m])
                    if k != "pairs" or r["version"] != "original":
                        continue
                    labels = []
                    if yes["named"] and not yes["unnamed"]:
                        labels.append("gain")
                    if not yes["named"]:
                        labels.append("miss")
                    if yes["named"]:
                        labels.append("pass")
                    for label in labels:
                        name = f"{l}-{label}"
                        if name in samples:
                            continue
                        folder = DEST / "examples" / name
                        folder.mkdir(exist_ok=True, parents=True)
                        (folder / "page.png").write_bytes(p)
                        outputs = []
                        for i, (t, q) in enumerate(items, 1):
                            ix = pred(q)["named"]
                            y, trace = writer.write(cues[ix], keys0, vals)
                            data = png(strip(y)) if len(y) else b""
                            assert (trace[-1] == 0) == r["stopped"][ix] and data == (
                                z.read(r["emitted"][ix]) if r["emitted"][ix] else b""
                            )
                            strip(pixels(q)).save(folder / f"question{i}.png")
                            if data:
                                (folder / f"answer{i}.png").write_bytes(data)
                            outputs.append(
                                dict(
                                    request=q,
                                    wanted=t,
                                    index=ix,
                                    stopped=trace[-1] == 0,
                                    image=r["emitted"][ix],
                                )
                            )
                        samples[name] = dict(
                            entry=r["entry"],
                            head=r["head"],
                            page=r["page"],
                            frame=f["frame"],
                            outputs=outputs,
                            both_exact=yes,
                        )
                        write_json(folder / "reading.json", samples[name])
    for (m, l, _, _), values in groups.items():
        if len(values) > 1:
            assert len(values) == 6
            add(retained, f"{m}/{l}/full-six", all(values))
    from scripts.author_pictured_modifiers import WORK as MOD_WORK

    owner = MOD_WORK / "yan-product"
    owner_cells = read_strip(owner / "question.png")
    ky, vy, fields = page((owner / "page.png").read_bytes())
    reference = ink_reference(fields, "zh", "full")
    yan = {}
    for m, router in models.items():
        ix, _ = router.locate(owner_cells)
        y, trace = writer.write(cues[ix], ky, vy)
        yan[m] = dict(
            index=ix,
            stopped=trace[-1] == 0,
            exact=trace[-1] == 0 and y.tobytes() == reference,
        )
    write_json(OUT / "decisions.json", decisions)
    write_json(
        dest,
        dict(
            routes=routes,
            physical=physical,
            retention=retained,
            examples=samples,
            owner_yan=yan,
            comparisons=comparisons,
            panel_sha=sha(OUT / "panel.json"),
            fit_sha=sha(OUT / "fit.json"),
            routes_sha=sha(OUT / "decisions.json"),
        ),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["reserve"]:
        reserve(read(OUT / "author.json"))
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Use reserve or no arguments")
