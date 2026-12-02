"""Transport two exchange witnesses to modern and historical ink with a frozen writer."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter
from scripts.evaluate_discourse_twins import binding
from scripts.fit_visual_spans import ARMS, Images
from scripts.natural_reason_data import FONTS, glyph
from scripts.train_discourse_twins import DATA, ROOT, digest, save_json, single_owner

BASE = ROOT / "references/evidence/visual_span_grammar"
PUBLIC = ROOT / "references/evidence/visual_span_specimen"
WORK = ROOT / "artifacts/visual_span_specimen"
PARQUET = ROOT / "datasets/ilm_etym/glyphs/evobc_oracle.parquet"
PLAN = ROOT / "references/visual_span_specimen_protocol.md"
PARENT_SHA = "b3ad655ea5cfe55eedd1077347af36e686bc46bd7a452a73a3210b5f1040c37d"
PARQUET_SHA = "c488e915105aa18da80d9425d058f860c01952df56c4c441c367b2882fd1644a"
PLAN_SHA = "5a85c122f8de099920925537ae6f486d59aa5a7e529a14a0175f544152fb7e00"
HEADS = ("言", "中")
PRESENTATIONS = ("english", "modern", "historical")
VIEWS = ("original", "exchanged")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def substitutions(groups, mapping):
    return [[mapping.get(w, w) for w in group] for group in groups]


def sentences(image):
    """Read original word runs; a blank raster row separates complete clauses."""
    groups = [[]]
    for line in read_runs(image):
        if line:
            groups[-1].extend(line)
        else:
            check(groups[-1], "Empty or repeated clause break")
            groups.append([])
    check(groups[-1], "Empty final group")
    return groups


def archived(z, token):
    data = z.read(token + ".png")
    check(sha(data) == token, "Changed archived PNG")
    with Image.open(BytesIO(data)) as im:
        check(im.format == "PNG" and im.mode == "L", "Expected a native grayscale PNG")
        return im.copy()


def tiles(writer, images):
    found = {}
    position = 0
    for batch in pq.ParquetFile(PARQUET).iter_batches(batch_size=512, use_threads=False):
        if len(found) == len(HEADS):
            break
        for row in batch.to_pylist():
            char = row["char"]
            address = position
            position += 1
            if char not in HEADS or char in found or not any(row["bits"]):
                continue
            packed = row["bits"]
            check(len(packed) == 512 and row["stage"] == "oracle", "Wrong EVOBC stage or size")
            bits = np.unpackbits(np.frombuffer(packed, np.uint8), bitorder="big").reshape(64, 64)
            density = Image.fromarray(bits * np.uint8(255))
            reduced = density.resize((32, 32), Image.Resampling.BOX)
            historic = reduced.tobytes()
            modern = glyph(char)
            check(any(historic) and any(modern) and len(modern) == 1024, "Empty or misshaped specimen")
            check(historic not in writer.address, "Historical tile belongs to the learned palette")
            provenance = dict(
                char=char,
                parquet_row_zero_based=address,
                glyph_id=row["glyph_id"],
                source=row["source"],
                stage=row["stage"],
                packed_bits_sha256=sha(packed),
                foreground_pixels_64=int(bits.sum()),
                original_64_png=images.add(Image.fromarray(255 - bits * np.uint8(255))),
                modern_png=images.add(picture([modern])),
                historical_png=images.add(picture([historic])),
                modern_ink_sha256=sha(modern),
                historical_ink_sha256=sha(historic),
                historical_in_literals=False,
                modern_in_literals=modern in writer.address,
            )
            found[char] = (provenance, modern, historic)
    check(set(found) == set(HEADS), "Missing registered specimen")
    modern = [found[c][1] for c in HEADS]
    historical = [found[c][2] for c in HEADS]
    check(len(set(modern + historical)) == 4, "The four treatments must use different ink")
    return {"modern": modern, "historical": historical}, [found[c][0] for c in HEADS]


def exchange_roster(parent):
    """Bind original witness positions and both versions to the exact registered JSONL slice."""
    check(digest(DATA / "manifest.json") == parent["corpus_manifest_sha256"], "Wrong corpus seal")
    original_hash, held_hash = sha256(), sha256()
    selected = {}
    with (DATA / "train.jsonl").open("rb") as stream:
        for _ in range(parent["train_families"]):
            original_hash.update(stream.readline())
        for case in parent["cases"]:
            blob = stream.readline()
            held_hash.update(blob)
            row = json.loads(blob)
            check(row["id"] == case["id"] and row["kind"] == case["kind"], "Wrong original roster")
            if row["kind"] == "exchange":
                selected[row["id"]] = row
    check(
        original_hash.hexdigest() == parent["fit_roster_sha256"]
        and held_hash.hexdigest() == parent["held_roster_sha256"],
        "Source roster digest disagreement",
    )
    return selected


def baseline(z, case):
    views = []
    for view in case["views"]:
        page = archived(z, view["source"])
        target = sentences(archived(z, view["target"]))
        words = [word for line in read_runs(page) for word in line]
        answers = {arm: sentences(archived(z, view["arms"][arm]["answer"])) for arm in ARMS}
        views.append((page, words, target, answers))
    return views


def witnesses(views, row, released):
    if released is None:
        pair = row["witnesses"]
        offsets = [row["src"].index(w) for w in pair]
    else:
        offsets = released["original_witness_offsets"]
    words = [views[0][1][i] for i in offsets]
    check(len(words) == len(set(words)) == 2, "Exchange needs two distinct witness images")
    if released is None:
        # Check the entire association of fitted corpus IDs with original source
        # and target ink, including new words in the recorded reference.
        catalogue = {}
        for prefix, (_, source, groups, _) in zip(("", "twin_"), views, strict=True):
            for ids, runs in zip(
                (row[prefix + "src"], *row[prefix + "groups"]), (source, *groups), strict=True
            ):
                for word_id, ink in zip(ids, runs, strict=True):
                    check(catalogue.setdefault(word_id, ink) == ink, "Inconsistent corpus ID in original PNG")
        check(len(catalogue) == len(set(catalogue.values())), "Aliased corpus words in the pictured family")
        check(words == [catalogue[i] for i in pair], "Wrong witness addresses")
    else:
        check(list(map(sha, words)) == released["witness_ink_sha256"], "Public witness address changed")
    swap = dict(zip(words, reversed(words)))
    for side, (_, src, target, _) in enumerate(views):
        check(
            all(w in src for w in words) and binding({"kind": "exchange", "witnesses": words}, target, side),
            "Missing exclusive witness in the original data",
        )
    check(
        substitutions([views[0][1]], swap)[0] == views[1][1]
        and substitutions(views[0][2], swap) == views[1][2],
        "Both original views must exchange the witnesses",
    )
    return words, offsets


def evaluate_case(writer, images, case, views, words, offsets, treatments):
    visible = {w for _, src, target, _ in views for group in (src, *target) for w in group}
    other = visible.difference(words)
    result = dict(
        id=case["id"],
        overlaps_original_fit=case["overlaps_fit"],
        original_witness_offsets=offsets,
        witness_ink_sha256=list(map(sha, words)),
        collisions={},
        presentations={},
    )
    for name in PRESENTATIONS:
        replacement = treatments.get(name, words)
        result["collisions"][name] = [HEADS[i] for i, tile in enumerate(replacement) if tile in other]
        mapping = dict(zip(words, replacement))
        present = []
        for side, (english, src, original_target, original_answers) in enumerate(views):
            source = substitutions([src], mapping)[0]
            page = english if name == "english" else picture(source)
            check([w for line in read_runs(page) for w in line] == source, "Source changed in layout")
            # Free outputs depend only on this pictured source and the frozen grammar.
            replies = {a: writer.answer(page, a) for a in ARMS}
            target = substitutions(original_target, mapping)
            target_image = render_answer(target)
            check(sentences(target_image) == target, "Target clause boundaries changed in layout")
            view = dict(source=images.add(page), target=images.add(target_image), arms={})
            old_view = case["views"][side]
            if name == "english":
                check(all(view[k] == old_view[k] for k in ("source", "target")), "English input/target drift")
            for arm, (image, rule) in replies.items():
                groups = sentences(image)
                expected = substitutions(original_answers[arm], mapping)
                answer = images.add(image)
                transported = images.add(render_answer(expected))
                exact = groups == target
                agreement = groups == expected
                bound = binding({"kind": "exchange", "witnesses": replacement}, groups, side)
                check(
                    exact == (answer == view["target"]) and agreement == (answer == transported),
                    "Native image and grouped-word comparisons disagree",
                )
                if name == "english":
                    old = old_view["arms"][arm]
                    check(
                        agreement
                        and (answer, rule, exact, bound)
                        == (old["answer"], old["rule"], old["exact"], old["bound"]),
                        "English baseline drift",
                    )
                view["arms"][arm] = dict(
                    answer=answer,
                    transported_english=transported,
                    rule=rule,
                    exact=exact,
                    bound=bound,
                    agrees=agreement,
                )
            present.append(view)
        result["presentations"][name] = present
    result["collision"] = any(result["collisions"].values())
    return result


def summarize(cases):
    def both(case, name, arm, field):
        return not case["collision"] and all(v["arms"][arm][field] for v in case["presentations"][name])

    def learned(case, name, arm):
        return all(v["arms"][arm]["rule"] is not None for v in case["presentations"][name])

    counts, comparison = {}, {}
    for arm in ARMS:
        counts[arm] = {}
        for name in PRESENTATIONS:
            matched = [c for c in cases if learned(c, "english", arm)]
            counts[arm][name] = dict(
                families=len(cases),
                both_exact=sum(both(c, name, arm, "exact") for c in cases),
                both_bound=sum(both(c, name, arm, "bound") for c in cases),
                both_agree=sum(both(c, name, arm, "agrees") for c in cases),
                both_rules=sum(learned(c, name, arm) for c in cases),
                english_both_rules=len(matched),
                both_agree_given_english_rules=sum(both(c, name, arm, "agrees") for c in matched),
            )
        comparison[arm] = {}
        for field in ("exact", "bound", "agrees"):
            outcomes = [(both(c, "modern", arm, field), both(c, "historical", arm, field)) for c in cases]
            comparison[arm][field] = dict(
                both=outcomes.count((True, True)),
                modern_only=outcomes.count((True, False)),
                historical_only=outcomes.count((False, True)),
                neither=outcomes.count((False, False)),
            )
    picked = {}
    for c in cases:
        success = both(c, "historical", "flexible", "exact")
        if success and learned(c, "historical", "flexible"):
            picked.setdefault("first_both_exact_with_rules", c["id"])
        if not success:
            picked.setdefault("first_failure", c["id"])
    return counts, comparison, picked


def examples(stage, cases, specimens, picked):
    with ZipFile(stage / "outputs.zip") as src, ZipFile(stage / "examples.zip", "x") as dst:

        def save(path, token):
            blob = src.read(token + ".png")
            check(sha(blob) == token, "Wrong example address")
            dst.writestr(ZipInfo(path + ".png"), blob)

        for s in specimens:
            for field in ("original_64_png", "historical_png", "modern_png"):
                save(f"tiles/U+{ord(s['char']):04X}/{field}", s[field])
        for label, family in picked.items():
            c = next(c for c in cases if c["id"] == family)
            for name, views in c["presentations"].items():
                for side, v in enumerate(views):
                    stem = f"{label}/{family}/{name}/{VIEWS[side]}/"
                    for key in ("source", "target"):
                        save(stem + key, v[key])
                    for arm in ARMS:
                        save(stem + arm, v["arms"][arm]["answer"])


def main(replay):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.nice(10)
    signal.alarm(360)
    start = monotonic()
    private = WORK if replay is None else replay
    public = PUBLIC if replay is None else replay
    private.mkdir(parents=True, exist_ok=True)
    with single_owner(private / "owner.lock"), TemporaryDirectory(dir=private) as scratch:
        stage = Path(scratch)
        check(not (public / "result.json").exists(), "A frozen result already occupies the destination")
        check(
            digest(PLAN) == PLAN_SHA
            and digest(PARQUET) == PARQUET_SHA
            and digest(BASE / "result.json") == PARENT_SHA,
            "Wrong protocol, specimen source or fit",
        )
        parent = json.loads((BASE / "result.json").read_bytes())
        check(
            parent["held_families"] == len(parent["cases"]) == 256
            and digest(BASE / "outputs.zip") == parent["archive_sha256"],
            "Incomplete English output archive",
        )
        for name, expected in parent["model"].items():
            check(digest(MODEL / name) == expected, "Changed model export")
        for name, expected in parent["code"].items():
            check(digest(ROOT / name) == expected, f"Changed parent implementation: {name}")
        roster = [c for c in parent["cases"] if c["kind"] == "exchange"]
        previous = None if replay is None else json.loads((PUBLIC / "result.json").read_bytes())
        rows = exchange_roster(parent) if previous is None else {c["id"]: c for c in previous["cases"]}
        check([c["id"] for c in roster] == list(rows), "Exchange roster coverage/order mismatch")
        writer = SpanImageWriter(MODEL)
        cases = []
        with ZipFile(BASE / "outputs.zip") as original, ZipFile(stage / "outputs.zip", "x") as archive:
            images = Images(archive)
            treatments, specimens = tiles(writer, images)
            for case in roster:
                views = baseline(original, case)
                r = rows[case["id"]]
                words, offsets = witnesses(views, r, None if previous is None else r)
                cases.append(evaluate_case(writer, images, case, views, words, offsets, treatments))
        counts, comparison, picked = summarize(cases)
        examples(stage, cases, specimens, picked)
        with ZipFile(stage / "outputs.zip") as z:
            names = z.namelist()
            check(
                len(names) == len(images.saved) and all(n == sha(z.read(n)) + ".png" for n in names),
                "Content-addressed archive failed readback",
            )
        record = dict(
            protocol_sha256=PLAN_SHA,
            parent_result_sha256=PARENT_SHA,
            parent_archive_sha256=parent["archive_sha256"],
            model=parent["model"],
            held_roster_sha256=parent["held_roster_sha256"],
            source_families=256,
            exchanges=len(cases),
            omitted_hedges=256 - len(cases),
            presentations=list(PRESENTATIONS),
            view_order=list(VIEWS),
            arms=list(ARMS),
            native_replies=len(cases) * 2 * len(ARMS) * len(PRESENTATIONS),
            colliding_families=sum(c["collision"] for c in cases),
            collision_rule="Any tile collision with another source or reference word in either version retains the family and zeroes primary successes.",
            assignment="In registered witness order, assign 言 then 中 on both views. Substitute whole equal word images simultaneously.",
            parquet=str(PARQUET.relative_to(ROOT)),
            parquet_sha256=PARQUET_SHA,
            specimens=specimens,
            bitmap="Release order, first nonempty 512-byte row per headword. Row-major 64 by 64, most significant bit first, one for ink. Average ink density in each 2 by 2 block with Pillow BOX, yielding one 32 by 32 cell. PNGs show dark ink on white.",
            modern_renderer="scripts.natural_reason_data.glyph",
            modern_font=FONTS[0].name,
            modern_font_sha256=digest(FONTS[0]),
            attribution=[
                parent["licence"],
                "Historical specimens: Guan et al., EVOBC (HaisuGuan/EVOBC), CC BY-NC-SA 4.0. The historical adaptations retain that licence.",
                "Modern tiles: Noto Sans CJK, SIL Open Font License 1.1.",
            ],
            counts=counts,
            modern_vs_historical=comparison,
            selected=picked,
            unique_pngs=len(images.saved),
            complete_archive="artifacts/visual_span_specimen/outputs.zip",
            archive_sha256=digest(stage / "outputs.zip"),
            archive_bytes=(stage / "outputs.zip").stat().st_size,
            public_examples="references/evidence/visual_span_specimen/examples.zip",
            examples_sha256=digest(stage / "examples.zip"),
            recipe="From the repository root run python -m scripts.evaluate_span_specimens --replay EMPTY_DIRECTORY. This rebuilds the complete archive from the public fit images, recorded witness positions, parquet and frozen model, and verifies its SHA-256. Requires the recorded Noto font.",
            code={
                str(p.relative_to(ROOT)): digest(p)
                for p in [
                    Path(__file__).resolve(),
                    ROOT / "scripts/etym/build_glyphs.py",
                    ROOT / "scripts/natural_reason_data.py",
                    ROOT / "scripts/etym/dictionary_stream.py",
                    ROOT / "scripts/etym/dictionary_parts.py",
                ]
            },
            cases=cases,
        )
        if previous is not None:
            check(all(previous[k] == record[k] for k in record), "Public replay differs from frozen evidence")
        record.update(
            seconds=monotonic() - start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
        )
        check(
            record["seconds"] < 360 and record["peak_rss_bytes"] < 3 * 2**30, "Registered CPU budget exceeded"
        )
        save_json(stage / "result.json", record)
        public.mkdir(parents=True, exist_ok=True)
        for filename, directory in (
            ("outputs.zip", private),
            ("examples.zip", public),
            ("result.json", public),
        ):
            destination = directory / filename
            if destination.exists():
                check(digest(destination) == digest(stage / filename), f"Different existing {filename}")
            else:
                (stage / filename).replace(destination)
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "exchanges",
                        "colliding_families",
                        "counts",
                        "selected",
                        "seconds",
                        "peak_rss_bytes",
                        "archive_sha256",
                    )
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Reproduce frozen public evidence into a new directory")
    main(parser.parse_args().replay)
