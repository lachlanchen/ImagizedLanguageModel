"""Rebuild the 46 accepted optical training targets by motor address on CPU.

Run from the repository root with python -m scripts.audit_optical_spelling.
Only pinned atlas ink and one page PNG supply assets. Target PNGs specify
oracle requests; the shared question and supervised text are never read.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile
import zlib

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

from PIL import Image
from ilm.visual_lm.ink_spelling import Address, CELL_BYTES, InkBank, InkSpeller, cells
from ilm.visual_lm.natural_reason import picture, read_runs, row_picture

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/optical_spelling"
PACK = ROOT / "datasets/ilm_etym/origin_sentences/training_pngs.zip"
ATLAS = ROOT / "models/paired_reason_revision/atlas.zip"
PREVIOUS = PACK.with_name("result.json")
PROTOCOL = ROOT / "references/optical_spelling_reachability_protocol.md"
PINS = {
    PACK: "35ec067124e21f397ac24ff121e5890f596d02bdd788bb8e5d31b90eab6a6829",
    ATLAS: "13e1dcb9c5134df6156546d00d90f8eee9e94b1bfb42b995315ad6ed3f8c6d60",
    PREVIOUS: "08d81d23e2c07882fd7089d541680e3a13e948c669af22067f3a48ef12bbb665",
    PROTOCOL: "a3f82204c82172f2296aa1ac43614ee1738dc1334d84ce6c23aa97958c20a1c5",
}
# Order gives the whole-word and one-cell-copy tie priority.
ROUTES = {
    "source_words": ("s", ""),
    "prior_words": ("p", ""),
    "word_only": ("ps", ""),
    "prior_only": ("p", "p"),
    "prior_glyphs": ("ps", "p"),
    "prior_and_source_glyphs": ("ps", "ps"),
}
COUNT_KEYS = ("target_words", "copied_words", "spelled_words", "unreachable_words",
              "copy_prior", "copy_source", "glyph_prior", "glyph_source", "glyph_emissions",
              "reachable_word_actions", "unavailable_glyph_occurrences_in_unreachable_words")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


@lru_cache(maxsize=16384)
def shape_id(shape):
    return digest(shape)


def unpack(blob):
    with Image.open(BytesIO(blob)) as img:
        check(img.format == "PNG" and img.mode == "L", "Expected native grayscale PNG")
        return img.copy()


def groups(image):
    out = [[]]
    for row in read_runs(image):
        if row:
            out[-1].extend(row)
        else:
            check(bool(out[-1]), "Leading or repeated group separator")
            out.append([])
    check(len(out) == 2 and all(out), "Expected two populated target groups")
    return out


def render(group_words):
    rows = []
    for group in group_words:
        if rows:
            rows.append([])
        rows.extend(read_runs(picture(group, columns=80)))
    img = row_picture(rows)
    sink = BytesIO()
    img.save(sink, format="PNG", compress_level=1)
    return sink.getvalue()


def size_report(shapes):
    ordered = sorted(shapes)
    raw = b"".join(ordered)
    compressed = zlib.compress(raw, level=9)
    return dict(shapes=len(ordered), raw_bytes=len(raw), zlib9_bytes=len(compressed),
                raw_sha256=digest(raw), zlib9_sha256=digest(compressed))


def counts_zero():
    return Counter(dict.fromkeys(COUNT_KEYS, 0))


def by_id(counter):
    return {shape_id(k): v for k, v in sorted(counter.items(), key=lambda kv: shape_id(kv[0]))}


def run_arm(arm, bank, target, reference_png):
    word_labels, glyph_labels = ROUTES[arm]
    word_banks = {k: bank[k] for k in word_labels}
    glyph_banks = {k: bank[k] for k in glyph_labels}
    motor = InkSpeller(word_banks, glyph_banks)
    available_words = set().union(*(b.word_index for b in word_banks.values()))
    available_cells = set().union(*(b.glyph_index for b in glyph_banks.values()))
    totals, missing = counts_zero(), Counter()
    paths, reconstructed = [], []
    for group in target:
        line, realized = [], []
        for w in group:
            totals["target_words"] += 1
            parts = cells(w)
            path = motor.oracle(w)
            unsupported = [g for g in parts if g not in available_cells]
            can_copy = w in available_words
            check((path is not None) == (can_copy or not unsupported), "Word coverage disagreement")
            if path is None:
                totals["unreachable_words"] += 1
                totals["unavailable_glyph_occurrences_in_unreachable_words"] += len(unsupported)
                missing.update(unsupported)
                line.append(None)
                continue
            check(len(path) == (1 if can_copy else len(parts)), "Nonminimal word path")
            # emit gets original bank positions only; target bytes are compared afterwards.
            written = motor.emit(path)
            check(written == w, "Bank replay produced the wrong word")
            realized.append(written)
            if can_copy:
                check(len(path) == 1 and path[0].cell is None, "Copy route mismatch")
                totals["copied_words"] += 1
                totals["copy_prior" if path[0].bank == "p" else "copy_source"] += 1
            else:
                totals["spelled_words"] += 1
                for a in path:
                    check(a.cell is not None, "Incomplete spelling route")
                    totals["glyph_prior" if a.bank == "p" else "glyph_source"] += 1
                totals["glyph_emissions"] += len(path)
            totals["reachable_word_actions"] += len(path)
            line.append([[a.bank, a.word] if a.cell is None else [a.bank, a.word, a.cell] for a in path])
        paths.append(line)
        reconstructed.append(realized)
    possible = totals["unreachable_words"] == 0
    emitted_sha = None
    if possible:
        png = render(reconstructed)
        emitted_sha = digest(png)
        check(png == reference_png and groups(unpack(png)) == target, "Full target PNG differs")
    check(totals["copied_words"] + totals["spelled_words"] + totals["unreachable_words"]
          == totals["target_words"], "Word accounting disagreement")
    check(totals["reachable_word_actions"] == totals["copied_words"] + totals["glyph_emissions"],
          "Action accounting disagreement")
    return dict(counts=dict(totals), complete=possible, reconstructed_png_sha256=emitted_sha,
                minimum_complete_content_actions=totals["reachable_word_actions"] if possible else None,
                missing_glyph_occurrences=by_id(missing)), paths


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n")


def verify_traces(path, pack, atlas, cases):
    """Independent pointer replay from serialized paths and fresh asset reads."""
    paths = json.loads(gzip.decompress(path.read_bytes()))
    check(list(paths) == list(cases), "Serialized case roster mismatch")
    prior = [atlas.read(n) for n in sorted(atlas.namelist())]
    for case, by_arm in paths.items():
        page = unpack(pack.read(case + "/page.png"))
        source = [w for row in read_runs(page) for w in row]
        ref = pack.read(case + "/target.png")
        words = groups(unpack(ref))
        stores = {"p": prior, "s": source}
        check(by_arm.keys() == ROUTES.keys(), "Serialized arm coverage mismatch")
        for arm, lines in by_arm.items():
            copied_from, spelled_from = ROUTES[arm]
            emitted = []
            missed = work = 0
            for line, expected in zip(lines, words, strict=True):
                realized = []
                for path_to_word, w in zip(line, expected, strict=True):
                    if path_to_word is None:
                        missed += 1
                        continue
                    pieces = []
                    for item in path_to_word:
                        k, idx, *cell = item
                        check(k in (spelled_from if cell else copied_from), "Wrong replay palette")
                        check(0 <= idx < len(stores[k]), "Invalid replay word address")
                        asset = stores[k][idx]
                        if cell:
                            j, = cell
                            check(0 <= j < len(asset)//1024, "Invalid replay glyph address")
                            pieces.append(asset[1024*j:1024*(j+1)])
                        else:
                            check(len(path_to_word) == 1, "Nonexclusive copy")
                            pieces.append(asset)
                    ink = b"".join(pieces)
                    check(ink == w, "Independent replay word mismatch")
                    realized.append(ink)
                    work += len(path_to_word)
                emitted.append(realized)
            stats = cases[case]["arms"][arm]
            check(missed == stats["counts"]["unreachable_words"] and
                  work == stats["counts"]["reachable_word_actions"], "Independent work recount mismatch")
            if not missed:
                check(digest(render(emitted)) == digest(ref) == stats["reconstructed_png_sha256"],
                      "Serialized addresses failed to reproduce the committed PNG")


def audit(stage):
    start = time.monotonic()
    for path, expected in PINS.items():
        check(digest(path.read_bytes()) == expected, f"Pinned input mismatch: {path}")
    old = json.loads(PREVIOUS.read_bytes())["counts"]
    cases, traces = {}, {}
    source_freq, target_freq = Counter(), Counter()
    source_words, target_words = set(), set()
    source_outside, target_outside, target_outside_local = Counter(), Counter(), Counter()
    source_locations, target_locations = {}, {}
    compressed_png_bytes = Counter()
    sums = {arm:counts_zero() for arm in ROUTES}
    full_sums = {arm:counts_zero() for arm in ROUTES}
    complete = Counter(dict.fromkeys(ROUTES, 0))
    with ZipFile(ATLAS) as atlas, ZipFile(PACK) as pack:
        names = sorted(atlas.namelist())
        check(names == [f"{i:06d}.ink" for i in range(1,len(names)+1)], "Unexpected atlas addressing")
        prior = InkBank(atlas.read(n) for n in names)
        atlas_g = set(prior.glyph_index)
        roster = sorted(n[:3] for n in pack.namelist() if re.fullmatch(r"\d{3}/target\.png", n))
        expected = ["question.png"] + [k + s for k in roster for s in ("/page.png", "/target.png")]
        check(sorted(pack.namelist()) == sorted(expected) and len(roster) == old["accepted"] == 46,
              "Unexpected archive roster")
        for case in roster:
            page_blob, target_blob = [pack.read(case + s) for s in ("/page.png", "/target.png")]
            page, target_image = unpack(page_blob), unpack(target_blob)
            rows = read_runs(page)
            check(len(rows) >= 2 and all(rows), "Source must include the headword and body")
            source = InkBank(w for row in rows for w in row)
            bank = {"p":prior, "s":source}
            target = groups(target_image)
            target_flat = [w for group in target for w in group]
            case_source_shapes = Counter(g for w in source.words for g in cells(w))
            case_target_shapes = Counter(g for w in target_flat for g in cells(w))
            source_freq.update(case_source_shapes)
            target_freq.update(case_target_shapes)
            source_words.update(source.words)
            target_words.update(target_flat)
            src_extra = case_source_shapes.keys() - atlas_g
            tgt_extra = case_target_shapes.keys() - atlas_g
            unsupported = tgt_extra - case_source_shapes.keys()
            for subset, freq, total in ((src_extra,case_source_shapes,source_outside),
                                        (tgt_extra,case_target_shapes,target_outside),
                                        (unsupported,case_target_shapes,target_outside_local)):
                total.update({g:freq[g] for g in subset})
            for label, ws, locs, unseen in (("source",source.words,source_locations,src_extra),
                                            ("target",target_flat,target_locations,tgt_extra)):
                for i,w in enumerate(ws):
                    for j,g in enumerate(cells(w)):
                        if g in unseen:
                            locs.setdefault(shape_id(g), [case, i, j])
            stats, arm_paths = {}, {}
            for arm in ROUTES:
                stats[arm], arm_paths[arm] = run_arm(arm, bank, target, target_blob)
                sums[arm].update(stats[arm]["counts"])
                if stats[arm]["complete"]:
                    complete[arm] += 1
                    full_sums[arm].update(stats[arm]["counts"])
            traces[case] = arm_paths
            compressed_png_bytes.update(source=len(page_blob),target=len(target_blob))
            cases[case] = dict(
                source_png_sha256=digest(page_blob), target_png_sha256=digest(target_blob),
                source_px=page.size, target_px=target_image.size, source_png_bytes=len(page_blob),
                target_png_bytes=len(target_blob), head_words=len(rows[0]), source_words=len(source.words),
                source_distinct_words=len(source.word_index), target_group_word_counts=list(map(len,target)),
                target_distinct_words=len(set(target_flat)), source_glyph_occurrences=sum(case_source_shapes.values()),
                target_glyph_occurrences=sum(case_target_shapes.values()), target_distinct_shapes=len(case_target_shapes),
                source_palette=size_report(case_source_shapes), prior_plus_page_palette=size_report(atlas_g|src_extra),
                source_additional_palette=size_report(src_extra),
                source_shapes_absent_from_prior=sorted(map(shape_id,src_extra)),
                target_shapes_absent_from_prior=sorted(map(shape_id,tgt_extra)),
                target_shapes_absent_from_prior_and_this_page=sorted(map(shape_id,unsupported)), arms=stats)
        compressed = gzip.compress(json.dumps(traces,separators=(",",":")).encode(),compresslevel=9,mtime=0)
        trace_file = stage / "paths.json.gz"
        trace_file.write_bytes(compressed)
        verify_traces(trace_file, pack, atlas, cases)
    check(sums["word_only"]["target_words"] == old["words"] and
          sums["word_only"]["copied_words"] == old["atlas_or_source_words"] and
          sums["source_words"]["copied_words"] == old["source_words"] and
          complete["word_only"] == old["exact_source_and_atlas"], "Prior copy counts disagree")
    write_json(stage / "cases.json",cases)
    shapes = dict(prior=sorted(map(shape_id,atlas_g)), source_occurrences=by_id(source_freq),
                  target_occurrences=by_id(target_freq), source_outside_prior=by_id(source_outside),
                  target_outside_prior=by_id(target_outside),
                  target_outside_prior_and_own_page=by_id(target_outside_local),
                  first_source_address_outside_prior=source_locations, first_target_address_outside_prior=target_locations)
    write_json(stage / "shapes.json", shapes)
    storage = dict(atlas_zip_bytes=ATLAS.stat().st_size, training_zip_bytes=PACK.stat().st_size,
                   archived_png_member_bytes=dict(compressed_png_bytes), atlas_word_assets=len(prior.words),
                   atlas_distinct_words=len(prior.word_index), atlas_raw_word_bytes=sum(map(len,prior.words)),
                   atlas_glyph_occurrences=sum(map(len,prior.words))//CELL_BYTES, atlas_palette=size_report(atlas_g),
                   source_union_palette=size_report(source_freq), target_union_palette=size_report(target_freq),
                   page_increment_zlib9_bytes_sum=sum(c["source_additional_palette"]["zlib9_bytes"] for c in cases.values()),
                   page_union_zlib9_bytes_sum=sum(c["prior_plus_page_palette"]["zlib9_bytes"] for c in cases.values()))
    result = dict(
        oracle=True, description="Reference-supplied exact path existence, selection and stopping are untested.",
        registration="846695b7", inputs={str(p.relative_to(ROOT)):v for p,v in PINS.items()},
        software={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in
                  (Path(__file__).resolve(), ROOT/"ilm/visual_lm/ink_spelling.py",ROOT/"ilm/visual_lm/natural_reason.py")},
        cases=len(cases), storage=storage,
        palette_encoding="Sorted distinct 1024-byte unlabelled ink cells, concatenated; actual zlib level-9 length. "
                         "No lookup index or archive header included; an encoded empty stream is 8 bytes.",
        distinct_source_words=len(source_words), distinct_target_words=len(target_words),
        total_source_words=sum(c["source_words"] for c in cases.values()),
        target_glyph_occurrences=sum(target_freq.values()), source_glyph_occurrences=sum(source_freq.values()),
        source_shapes_absent_from_prior=len(source_outside), target_shapes_absent_from_prior=len(target_outside),
        target_shapes_absent_from_prior_and_own_page=len(target_outside_local),
        missing_target_shape_occurrences_prior=sum(target_outside.values()),
        missing_target_shape_occurrences_prior_and_own_page=sum(target_outside_local.values()),
        cases_needing_new_target_shapes_beyond_prior=sum(bool(c["target_shapes_absent_from_prior"]) for c in cases.values()),
        arms={a:dict(word_banks=list(ROUTES[a][0]), glyph_banks=list(ROUTES[a][1]),complete_targets=complete[a],
                     all_word_occurrences=dict(sums[a]),complete_targets_only=dict(full_sums[a])) for a in ROUTES},
        registered_threshold=42, meets_threshold=complete["prior_and_source_glyphs"]>=42,
        path_schema="Case -> arm -> sentence -> word -> actions; null = unreachable. "
                    "Each action [bank,word] copies the word or [bank,word,cell] emits one cell. "
                    "p = sorted prior .ink members, s = page words in headword-then-body reading order. "
                    "Word and cell addresses are zero-based. Prefer whole words, then prior over source.",
        work_units="One action per whole-word copy or per single glyph emitted. Fixed layout, separators, "
                   "bank construction and stopping are outside content cost. No cost is assigned to an impossible complete path.",
        output_verification="Replayed serialized addresses from fresh eligible members and compared complete PNG bytes/SHA256. "
                            "Original reachable target PNGs already in the pinned training ZIP.",
        artifacts={n:dict(bytes=(stage/n).stat().st_size,sha256=digest((stage/n).read_bytes()))
                   for n in ("cases.json","shapes.json","paths.json.gz")},
        elapsed_seconds=time.monotonic()-start)
    write_json(stage / "result.json",result)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Stage the full receipt first. Identical rebuilds may verify a frozen result without rewriting it.
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        result = audit(stage)
        dest = OUT / "result.json"
        if dest.exists():
            existing = json.loads(dest.read_bytes())
            check({k:v for k,v in result.items() if k!="elapsed_seconds"} ==
                  {k:v for k,v in existing.items() if k!="elapsed_seconds"}, "Frozen result differs")
            for name,spec in result["artifacts"].items():
                check(digest((OUT/name).read_bytes())==spec["sha256"], "Damaged frozen evidence")
        else:
            for name in (*result["artifacts"], "result.json"):
                (stage/name).replace(OUT/name)
        print(json.dumps({a:[v["complete_targets"],v["all_word_occurrences"]["copied_words"],
                             v["all_word_occurrences"]["glyph_emissions"],v["all_word_occurrences"]["reachable_word_actions"]]
                          for a,v in result["arms"].items()}))


if __name__ == "__main__":
    main()
