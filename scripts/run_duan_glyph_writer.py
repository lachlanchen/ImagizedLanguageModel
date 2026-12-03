"""Fit, generate from isolated lemma images, and publish a single authenticated freeze."""

import argparse
from contextlib import contextmanager
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import resource
import shutil
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

from ilm.visual_lm import duan_page as page, duan_writer
from scripts import write_duan_glyph as cli
from scripts.etym import prepare_duan_commentary as data

ROOT = cli.ROOT
WORK = ROOT / "artifacts/duan_glyph_writer"
PUBLIC = ROOT / "references/evidence/duan_glyph_writer"
PROTOCOL = ROOT / "references/duan_glyph_writer_protocol.md"
REG = "85b52a349e5cfe722645b40a8760ccfdbc3e9aba57fd966a9ff1ce6e20aa6795"
MODEL = cli.MODEL
ARMS = ("local", "global", "exchanged")
digest = data.hashfile


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def pins():
    bindings = {
        str(Path(path).relative_to(ROOT)): digest(Path(path))
        for path in (
            PROTOCOL,
            data.RECEIPT,
            Path(data.__file__),
            Path(page.__file__),
            Path(duan_writer.__file__),
            Path(cli.__file__),
            Path(__file__),
        )
    }
    if digest(PROTOCOL) != REG:
        raise ValueError("Registration changed")
    return bindings


def select_tiles(indices):
    """Retain only addressed physical tiles; palette ID is never a feature."""
    result = {}
    with gzip.open(data._bound("palette.bin.gz"), "rb") as stream:
        for i, blob in enumerate(iter(lambda: stream.read(1024), b"")):
            if i in indices:
                result[i] = (page.tile_key(blob), blob)
    if len(result) != len(indices):
        raise ValueError("Missing addressed tiles")
    return result


def held_prefixes(path):
    # The versioned source schema writes the clause arrays before the notes as its last field.
    # Only the prefix is JSON-decoded. No held note or linkage is returned.
    with gzip.open(path, "rb") as stream:
        for line in stream:
            pos = line.find(b',"notes":')
            if pos < 0:
                raise ValueError("Missing sealed note field")
            prefix = json.loads(line[:pos] + b"}")
            yield {k: prefix[k] for k in ("id", "char", "clauses", "clause_ordinals")}


def held_sources():
    entries = list(held_prefixes(data._bound("test.sources.jsonl.gz")))
    tiles = select_tiles({i for r in entries for c in r["clauses"] for i in c})
    palette = {k: b for k, b in tiles.values()}
    rows = []
    for r in entries:
        start = len(rows)
        for j, clause in enumerate(r["clauses"]):
            keys = tuple(tiles[i][0] for i in clause)
            rows.append(
                dict(
                    id=f"{r['id']}/clause/{j}",
                    entry_id=r["id"],
                    headword=r["char"],
                    index=j,
                    ordinal=r["clause_ordinals"][j],
                    keys=keys,
                )
            )
        group = rows[start:]
        for j, c in enumerate(group):
            d = next(
                group[(j + k) % len(group)]
                for k in range(1, len(group))
                if group[(j + k) % len(group)]["keys"] != c["keys"]
            )
            c["donor_id"] = d["id"]
    return rows, palette


def sample_ids(rows):
    chosen = []
    seen = set()
    for r in sorted(
        rows, key=lambda r: sha256(("duan-glyph-blind-v1|" + r["id"]).encode()).digest()
    ):
        if r["headword"] not in seen:
            chosen.append(r["id"])
            seen.add(r["headword"])
        if len(chosen) == 24:
            break
    return chosen


def train(stage, bindings):
    started = monotonic()
    sources = list(data.read_rows(data._bound("train.sources.jsonl.gz")))
    refs = data.references("train")
    pairs = []
    for s, r in zip(sources, refs, strict=True):
        if s["id"] != r["id"]:
            raise ValueError("Training entry order")
        for note, link in zip(s["notes"], r["notes"], strict=True):
            if note["id"] != link["id"]:
                raise ValueError("Training note order")
            pairs.append((s["clauses"][link["target"]], note["query"]))
    tiles = select_tiles({i for pair in pairs for seq in pair for i in seq})
    palette = {k: b for k, b in tiles.values()}
    links = [
        (tuple(tiles[i][0] for i in c), tuple(tiles[i][0] for i in n)) for c, n in pairs
    ]
    prepared = monotonic()
    writer = duan_writer.GlyphWriter(links, palette)
    with (stage / MODEL.name).open("wb") as f:
        pickle.dump(writer, f, protocol=5)
    save(
        stage / "fit.json",
        dict(
            bindings=bindings,
            model_sha256=digest(stage / MODEL.name),
            entries=len(sources),
            headwords=len({r["char"] for r in sources}),
            links=len(links),
            distinct_training_lemmata=len(writer.lemmata),
            train_note_glyphs=writer.totals[()] - len(links),
            vocabulary=len(writer.keys),
            prep_seconds=prepared - started,
            fit_save_seconds=monotonic() - prepared,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


def store_png(z, seen, raw):
    key = sha256(raw).hexdigest()
    if key not in seen:
        z.writestr(ZipInfo(key + ".png"), raw, compress_type=ZIP_DEFLATED)
        seen.add(key)
    return key


def generate(stage, writer, fit, bindings):
    started = monotonic()
    rows, palette = held_sources()
    blind = sample_ids(rows)
    train_lemmata = set(writer.lemmata)
    seen = set()
    originals = {}
    with ZipFile(stage / "pixels.zip", "w") as archive:
        for row in rows:
            keys = row["keys"]
            if keys not in originals:
                raw = cli.png(page.pack_reply(keys, palette))
                with Image.open(BytesIO(raw)) as image:
                    if page.read_reply(image)[0] != keys:
                        raise ValueError("Source PNG decode mismatch")
                originals[keys] = store_png(archive, seen, raw)
        by_id = {r["id"]: r for r in rows}
        cases = []
        for r in rows:
            keys = r["keys"]
            src = originals[keys]
            donor = originals[by_id[r["donor_id"]]["keys"]]
            arms = {}
            for arm in ARMS:
                addressed = donor if arm == "exchanged" else src
                with Image.open(BytesIO(archive.read(addressed + ".png"))) as image:
                    out, record = cli.write(writer, image, global_only=arm == "global")
                record["png"] = store_png(archive, seen, cli.png(out))
                arms[arm] = record
            cases.append(
                {k: v for k, v in r.items() if k != "keys"}
                | dict(
                    source=src,
                    donor_source=donor,
                    seen_training_lemma=keys in train_lemmata,
                    arms=arms,
                )
            )
            if len(cases) % 200 == 0:
                print("Generated", len(cases), "of", len(rows), flush=True)
    if len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Duplicate held clause")
    save(
        stage / "emissions.json",
        dict(
            cases=cases,
            blind_sample=blind,
            model_sha256=fit["model_sha256"],
            bindings=bindings,
            pixels_sha256=digest(stage / "pixels.zip"),
            distinct_pngs=len(seen),
            unique_clauses=len(originals),
            unique_train_seen=sum(k in train_lemmata for k in originals),
            generation_seconds=monotonic() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    save(
        stage / "freeze.json",
        dict(
            files={n: digest(stage / n) for n in ("emissions.json", "pixels.zip")},
            model_sha256=fit["model_sha256"],
            fit_sha256=digest(MODEL.parent / "fit.json"),
            bindings=bindings,
        ),
    )


@contextmanager
def owner():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Assign one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))
    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise RuntimeError("Insufficient disk")
    with owner():
        signal.alarm(2700)
        bindings = pins()
        if not MODEL.parent.exists():
            with TemporaryDirectory(dir=MODEL.parent.parent) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                train(stage, bindings)
                stage.rename(MODEL.parent)
        fit = json.loads((MODEL.parent / "fit.json").read_bytes())
        if fit["bindings"] != bindings or fit["model_sha256"] != digest(MODEL):
            raise ValueError("Existing state does not match bound fit")
        dest = WORK / "emission"
        if not dest.exists():
            remaining = 2700 - fit["prep_seconds"] - fit["fit_save_seconds"]
            if remaining < 1:
                raise RuntimeError("Fit exhausted production time")
            signal.alarm(int(remaining))
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp) / "emission"
                stage.mkdir()
                generate(stage, cli.restore(MODEL), fit, bindings)
                emit = json.loads((stage / "emissions.json").read_bytes())
                if emit["generation_seconds"] > remaining:
                    raise RuntimeError("Production time ceiling")
                size = sum(
                    p.stat().st_size
                    for folder in (MODEL.parent, stage)
                    for p in folder.iterdir()
                )
                if size > 2 * 1024**3:
                    raise RuntimeError("Storage ceiling")
                stage.rename(dest)
        seal = json.loads((dest / "freeze.json").read_bytes())
        if (
            seal["bindings"] != bindings
            or seal["model_sha256"] != digest(MODEL)
            or seal["fit_sha256"] != digest(MODEL.parent / "fit.json")
            or any(digest(dest / n) != v for n, v in seal["files"].items())
        ):
            raise ValueError("Freeze does not bind current files")
        print("freeze.json SHA-256", digest(dest / "freeze.json"), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
