"""Freeze a second rendering of the assessed Duan cohort, then score sealed outputs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ilm.visual_lm import duan_page as raster
from scripts import score_duan_commentary as prior
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_cross_font import InkAdapter, PROTOTYPES, restore, score_image

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/duan_cross_font"
REG = ROOT / "references/duan_cross_font_protocol.md"
SERIF = data.FONT.with_name("NotoSerifCJK-Regular.ttc")
SERIF_SHA = "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77"
PRIOR_SHA = "b82081adc70fc8ff14863954a7d257dafb6df4a5043e167cf396152295c9e9fd"
REG_SHA = "024cf92566c577e0c4e2384f28eb8c6c4d8d310fd119fdf5494a6413a79813bf"
LEDGER_SHA = "bd5be190963a11cbcc644d967f9a18ac58096f799c47e0c0ad7cc0502ba45a2b"
ARMS = ("adapted", "raw", "lexical", "sans")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bind(path, digest):
    check(data.hashfile(path) == digest, f"Hash mismatch in {path}")


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )


def write_rows(path, rows):
    data.write_gzip(path, (data.line(r) for r in rows))


def png_ref(archive, image):
    blob = prior.png_bytes(image)
    key = sha256(blob).hexdigest()
    member = key + ".png"
    if member not in archive.NameToInfo:
        archive.writestr(ZipInfo(member), blob)
    return key


def train_bank(dest):
    seen = set()
    for entry in data.inputs("train"):
        for clause in entry["clauses"]:
            seen.update(clause)
        for note in entry["notes"]:
            seen.update(note["query"])
    palette = data.load_palette()
    data.write_gzip(dest, (palette[key] for key in sorted(seen)))
    return seen


class Typeface:
    def __init__(self, path, name):
        with TTFont(path, fontNumber=3) as face:
            check(face["name"].getDebugName(4) == name, "Unexpected face")
            self.cmap = set(face.getBestCmap())
        self.font = ImageFont.truetype(
            str(path), 26, index=3, layout_engine=ImageFont.Layout.BASIC
        )
        self.palette = {}

    @lru_cache(maxsize=None)
    def glyph(self, ch):
        if ord(ch) not in self.cmap:
            return None, "absent_from_cmap"
        image = Image.new("L", (32, 32))
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = draw.textbbox(
            (16, 25), ch, font=self.font, anchor="ms"
        )
        if right - left > 32 or bottom - top > 32:
            return None, "exceeds_cell"
        x = 16 + max(0, -left) - max(0, right - 32)
        y = 25 + max(0, -top) - max(0, bottom - 32)
        draw.text((x, y), ch, font=self.font, anchor="ms", fill=255)
        if not image.getbbox():
            return None, "empty_ink"
        blob = image.tobytes()
        key = raster.tile_key(blob)
        self.palette[key] = blob
        return key, None

    def keys(self, text):
        return tuple(self.glyph(ch)[0] for ch in text)


def stimuli():
    """Decode only edition fields identified by the sealed source manifest."""
    sources = list(data.inputs("test"))
    by_id = {e["id"]: e for e in sources}
    raw = {
        "duan/" + str(r["id"]): r
        for r in data.read_rows(data.SOURCE)
        if "duan/" + str(r["id"]) in by_id
    }
    for e, record in zip(
        sources, data.read_rows(data._bound("test.sources.jsonl.gz")), strict=True
    ):
        check(e["id"] == record["id"], "Changed entry order")
        notes = raw[e["id"]]["notes"]
        clauses = [data.normalize(notes[j]["text"]) for j in record["clause_ordinals"]]
        queries = [
            data.normalize(notes[int(n["id"].rsplit("/", 1)[1])]["note"])
            for n in e["notes"]
        ]
        yield e, clauses, queries


def emit(stage, adapter, train):
    sans, serif = (
        Typeface(data.FONT, "Noto Sans CJK TC"),
        Typeface(SERIF, "Noto Serif CJK TC"),
    )
    counts = {k: Counter() for k in ("page", "query")}
    result = []
    model = restore()
    old = iter(
        r
        for r in json.loads((prior.WORK / "emissions.json").read_bytes())["cases"]
        if r["split"] == "test"
    )
    with ZipFile(stage / "serif_pixels.zip", "w") as z:
        for e, clauses, queries in stimuli():
            sans_clauses = list(map(sans.keys, clauses))
            check(
                sans_clauses == e["clauses"],
                "Edition clauses differ from matched Sans source",
            )
            serif_clauses = list(map(serif.keys, clauses))
            sans_page = raster.pack_page(sans_clauses, sans.palette)
            page_sha = sha256(prior.png_bytes(sans_page)).hexdigest()
            supported_page = all(None not in c for c in serif_clauses)
            page = (
                raster.pack_page(serif_clauses, serif.palette)
                if supported_page
                else None
            )
            page_ref = png_ref(z, page) if supported_page else None
            unseen_page = any(k not in train for c in sans_clauses for k in c)
            for clause in clauses:
                counts["page"].update(clause)
            for n, text in zip(e["notes"], queries, strict=True):
                source = next(old)
                check(
                    n["id"] == source["id"]
                    and source["page_png"]["sha256"] == page_sha,
                    "Original page mismatch",
                )
                skeys = sans.keys(text)
                check(
                    skeys == n["query"],
                    "Edition query differs from matched Sans source",
                )
                snote = raster.pack_note(skeys, sans.palette)
                check(
                    sha256(prior.png_bytes(snote)).hexdigest()
                    == source["note_png"]["sha256"],
                    "Original note mismatch",
                )
                qkeys = serif.keys(text)
                supported_note = None not in qkeys
                note = (
                    raster.pack_note(qkeys, serif.palette) if supported_note else None
                )
                note_ref = png_ref(z, note) if supported_note else None
                counts["query"].update(text)
                si, sans_reply, slogits = score_image(model, sans_page, snote)
                sans_sha = sha256(prior.png_bytes(sans_reply)).hexdigest()
                matched = source["arms"]["learned"]
                check(
                    (si, sans_sha) == (matched["index"], matched["png"]["sha256"]),
                    "Matched Sans reply changed",
                )
                arms = dict(sans=dict(index=si, png=sans_sha, scores=slogits))
                for arm in ("raw", "lexical", "adapted"):
                    arms[arm] = None
                    if supported_page and supported_note:
                        index, reply, scores = score_image(
                            model,
                            page,
                            note,
                            adapter if arm == "adapted" else None,
                            arm == "lexical",
                        )
                        check(
                            raster.read_reply(reply)[0] == serif_clauses[index],
                            "Answer uses wrong input tiles",
                        )
                        arms[arm] = dict(
                            index=index, png=png_ref(z, reply), scores=scores
                        )
                result.append(
                    dict(
                        id=n["id"],
                        headword=e["char"],
                        entry_id=e["id"],
                        arms=arms,
                        page=page_ref,
                        note=note_ref,
                        sans_page=page_sha,
                        sans_note=source["note_png"]["sha256"],
                        unseen_page=unseen_page,
                        unseen_query=any(k not in train for k in skeys),
                    )
                )
        check(next(old, None) is None and len(result) == 1000, "Incomplete cohort")
    # Diagnostics are computed after all inference. They cannot alter any choice.
    mapping = adapter.map_tiles(serif.palette)
    glyphs = []
    for ch in sorted(counts["query"].keys() | counts["page"].keys()):
        key, reason = serif.glyph(ch)
        original = sans.glyph(ch)[0]
        glyphs.append(
            dict(
                codepoint=f"U+{ord(ch):04X}",
                sans=original,
                serif=key,
                mapped=mapping.get(key),
                missing=reason,
                in_train=original in train,
                page=counts["page"][ch],
                query=counts["query"][ch],
            )
        )
    write_rows(stage / "glyphs.jsonl.gz", glyphs)
    write_rows(stage / "emissions.jsonl.gz", result)


def freeze():
    check(not PUBLIC.exists(), "Existing cross-font release already present")
    prior.authenticate(PRIOR_SHA)
    bind(SERIF, SERIF_SHA)
    bind(data.FONT, data.FONT_HASH)
    bind(data.SOURCE, data.SOURCE_HASH)
    bind(REG, REG_SHA)
    bind(
        ROOT / "ilm/eye.py",
        "27a914fd2c99a0a4a682d7099fd1748e4d3d7d902cfa76f8303c2eb81271f14d",
    )
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        stage = Path(tmp) / "frozen"
        stage.mkdir()
        bank = Path(tmp) / "train_tiles.bin.gz"
        train = train_bank(bank)
        adapter = InkAdapter.load(bank)
        check(set(adapter.keys) == train, "TRAIN ink membership differs")
        emit(stage, adapter, train)
        write_json(
            stage / "freeze.json",
            dict(
                protocol=REG_SHA,
                prior_freeze=PRIOR_SHA,
                serif_font=SERIF_SHA,
                sans_font=data.FONT_HASH,
                model=data.hashfile(prior.MODEL),
                train_tiles=len(train),
                train_bank=data.hashfile(bank),
                train_sources=data.hashfile(data._bound("train.sources.jsonl.gz")),
                files={p.name: data.hashfile(p) for p in stage.iterdir()},
                code={
                    p: data.hashfile(ROOT / p)
                    for p in (
                        "ilm/eye.py",
                        "scripts/write_duan_cross_font.py",
                        "scripts/evaluate_duan_cross_font.py",
                    )
                },
            ),
        )
        PROTOTYPES.parent.mkdir(exist_ok=True)
        if PROTOTYPES.exists():
            bind(PROTOTYPES, data.hashfile(bank))
        else:
            bank.rename(PROTOTYPES)
        stage.rename(PUBLIC)
    print("Cross-font freeze", data.hashfile(PUBLIC / "freeze.json"))


def coverage(glyphs, rows):
    def one(group):
        return dict(
            codepoints=len(group),
            sans_tiles=len({g["sans"] for g in group}),
            page_cells=sum(g["page"] for g in group),
            query_cells=sum(g["query"] for g in group),
        )

    def detail(group):
        return dict(
            total=one(group), exact=one([g for g in group if g["mapped"] == g["sans"]])
        )

    return dict(
        all=one(glyphs),
        unsupported=one([g for g in glyphs if not g["serif"]]),
        supported_seen=detail([g for g in glyphs if g["serif"] and g["in_train"]]),
        supported_unseen=detail(
            [g for g in glyphs if g["serif"] and not g["in_train"]]
        ),
        affected_unseen_page=sum(r["unseen_page"] for r in rows),
        affected_unseen_query=sum(r["unseen_query"] for r in rows),
        affected_unseen_either=sum(r["unseen_query"] or r["unseen_page"] for r in rows),
        unsupported_page_notes=sum(r["page"] is None for r in rows),
        unsupported_query_notes=sum(r["note"] is None for r in rows),
        affected_unsupported=sum(r["page"] is None or r["note"] is None for r in rows),
    )


def score(expected):
    bind(PUBLIC / "freeze.json", expected)
    seal = json.loads((PUBLIC / "freeze.json").read_bytes())
    for name, digest in seal["files"].items():
        bind(PUBLIC / name, digest)
    bind(PROTOTYPES, seal["train_bank"])
    ledger = data.PUBLIC / "scores.jsonl.gz"
    bind(ledger, LEDGER_SHA)
    rows = list(data.read_rows(PUBLIC / "emissions.jsonl.gz"))
    grouped = defaultdict(list)
    labels = []
    for r, gold in zip(
        rows, (g for g in data.read_rows(ledger) if g["split"] == "test"), strict=True
    ):
        check(
            (r["id"], r["entry_id"], r["headword"])
            == (gold["id"], gold["entry_id"], gold["headword"]),
            "Case differs from prior release",
        )
        target = gold["target"]
        correct = {
            k: bool(r["arms"][k] and r["arms"][k]["index"] == target) for k in ARMS
        }
        check(correct["sans"] == gold["correct"]["learned"], "Original grade differs")
        labels.append(
            dict(id=r["id"], headword=r["headword"], target=target, correct=correct)
        )
        grouped[r["headword"]].append([int(correct[k]) for k in ARMS])
    means = np.array([np.mean(grouped[k], axis=0) for k in sorted(grouped)])
    overall = means.mean(axis=0)
    counts = {k: sum(r["correct"][k] for r in labels) for k in ARMS}
    pairs = {}
    for a, b in combinations(range(len(ARMS)), 2):
        x, y = ARMS[a], ARMS[b]
        flags = Counter((r["correct"][x], r["correct"][y]) for r in labels)
        rng = np.random.default_rng(20261204)
        diffs = means[:, a] - means[:, b]
        boot = []
        for _ in range(100):
            ids = rng.integers(len(means), size=(100, len(means)))
            boot.extend(diffs[ids].mean(axis=1))
        pairs[x + "-" + y] = dict(
            both=flags[True, True],
            gains=flags[True, False],
            losses=flags[False, True],
            neither=flags[False, False],
            headword_difference=diffs.mean(),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    first = {}
    with ZipFile(PUBLIC / "serif_pixels.zip") as archive, TemporaryDirectory(
        dir=PUBLIC
    ) as tmp:
        stage = Path(tmp)
        with ZipFile(stage / "specimens.zip", "w") as z:
            for row, label in zip(rows, labels, strict=True):
                diff = int(label["correct"]["adapted"]) - int(label["correct"]["raw"])
                if not diff:
                    continue
                group = "first_gain" if diff > 0 else "first_loss"
                if group in first:
                    continue
                files = dict(page=row["page"], note=row["note"]) | {
                    k: row["arms"][k]["png"] for k in ("adapted", "raw", "lexical")
                }
                for name, digest in files.items():
                    blob = archive.read(digest + ".png")
                    check(
                        sha256(blob).hexdigest() == digest, "Original specimen changed"
                    )
                    z.writestr(ZipInfo(f"{group}/{name}.png"), blob)
                with Image.open(BytesIO(archive.read(row["page"] + ".png"))) as page:
                    blob = prior.png_bytes(
                        raster.reply_from_page(page, label["target"])
                    )
                z.writestr(ZipInfo(f"{group}/linked_clause.png"), blob)
                first[group] = dict(
                    id=row["id"],
                    headword=row["headword"],
                    target=label["target"],
                    images=files | dict(linked_clause=sha256(blob).hexdigest()),
                )
        write_rows(stage / "scores.jsonl.gz", labels)
        report = dict(
            freeze=expected,
            prior_ledger=LEDGER_SHA,
            notes=len(rows),
            headwords=len(grouped),
            correct=counts,
            headword_accuracy=dict(zip(ARMS, overall)),
            pairs=pairs,
            specimens=first,
            bootstrap=dict(seed=20261204, draws=10000),
            coverage=coverage(list(data.read_rows(PUBLIC / "glyphs.jsonl.gz")), rows),
            qualifies=all(
                pairs[k]["ci95"][0] > 0 for k in ("adapted-raw", "adapted-lexical")
            ),
            files={p.name: data.hashfile(p) for p in stage.iterdir()},
        )
        write_json(stage / "score.json", report)
        for f in stage.iterdir():
            out = PUBLIC / f.name
            if out.exists():
                bind(out, data.hashfile(f))
            else:
                f.rename(out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cmd == "freeze":
        freeze()
    else:
        score(args.freeze_sha256)
