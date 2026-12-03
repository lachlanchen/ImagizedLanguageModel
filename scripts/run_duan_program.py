"""Fit the registered optical program motor and freeze all six development outputs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm import duan_page as page, duan_spelling_program as programs
from scripts import (
    run_duan_glyph_writer as native,
    write_duan_glyph as prior_cli,
    write_duan_program as cli,
)
from scripts.etym import (
    prepare_duan_commentary as bank,
    prepare_duan_copy_fields as fields,
)

ROOT = cli.ROOT
WORK = ROOT / "artifacts/duan_spelling_program"
PUBLIC = ROOT / "references/evidence/duan_spelling_program"
PROTOCOL = ROOT / "references/duan_spelling_program_protocol.md"
REG = "b5a26af8a0c532441f9a2c096a4ac93670ef49f1181c2018f22054a3028c304d"
PRIOR_HASH = "6bb9ffda786b6e4a22313d976f4d2b34b1b93b6fc30331262a92303f64006a7c"
digest = bank.hashfile
save = native.save
MODEL = cli.MODEL


def bindings():
    from ilm.visual_lm import duan_writer as prior_model

    if digest(PROTOCOL) != REG or digest(prior_cli.MODEL) != PRIOR_HASH:
        raise ValueError("Changed registered protocol or released prior")
    if (
        digest(fields.RECEIPT)
        != "4fe4cc899cbba08a1c3a1f3872c59454dcd5a5b12ec06cf6904663a0aac5994c"
        or digest(Path(fields.__file__))
        != "7a2403e1f0f30eb087beebffc2c32ca2c83be5db85d705285366472a36883787"
    ):
        raise ValueError("Changed frozen external-field release")
    return {
        str(Path(p).relative_to(ROOT)): digest(p)
        for p in (
            PROTOCOL,
            bank.RECEIPT,
            fields.RECEIPT,
            prior_cli.MODEL,
            Path(fields.__file__),
            Path(bank.__file__),
            Path(page.__file__),
            Path(programs.__file__),
            Path(prior_model.__file__),
            Path(native.__file__),
            Path(prior_cli.__file__),
            Path(cli.__file__),
            Path(__file__),
        )
    }


def train(stage, pins):
    start = monotonic()
    roster, palette = fields.sources("train")
    lookup = {(r["entry_id"], r["index"]): r for r in roster}
    links = []
    ids = []
    entries = set()
    occurrences = Counter()
    # Use the sealed notes and associations only from TRAIN. Select only the tiles
    # actually addressed by those notes; no prepared DEV reference is opened.
    source = list(bank.read_rows(bank._bound("train.sources.jsonl.gz")))
    tiles = native.select_tiles(
        {i for r in source for n in r["notes"] for i in n["query"]}
        | {i for r in source for c in r["clauses"] for i in c}
    )
    palette.update({k: b for k, b in tiles.values()})
    for s, ref in zip(source, bank.references("train"), strict=True):
        if s["id"] != ref["id"]:
            raise ValueError("Training entry mismatch")
        entries.add(s["id"])
        for n, a in zip(s["notes"], ref["notes"], strict=True):
            r = lookup[s["id"], a["target"]]
            if n["id"] != a["id"] or r["keys"] != tuple(
                tiles[i][0] for i in s["clauses"][a["target"]]
            ):
                raise ValueError("Training source or note mismatch")
            note = tuple(tiles[i][0] for i in n["query"])
            links.append((r["keys"], r["field"], note))
            ids.append(n["id"])
            occurrences[r["field_status"]] += 1
    if len(links) != 9710 or len(set(ids)) != len(ids):
        raise ValueError("Incomplete training roster")
    prep = monotonic()
    model = programs.ProgramWriter(links, palette)
    pids = {prog: i for i, prog in enumerate(model.programs)}
    first = {}
    slotted = 0
    slots = 0
    for ident, (_, field, note) in zip(ids, links, strict=True):
        index = pids[programs.induce(note, field)]
        out, positions, _ = model.execute(index, field)
        if tuple(out) != note:
            raise ValueError("Program failed native training reconstruction")
        first.setdefault(index, ident)
        slotted += bool(positions)
        slots += len(positions)
    with (stage / MODEL.name).open("wb") as f:
        pickle.dump(model, f, protocol=5)
    catalogue = stage / "programs.jsonl.gz"
    bank.write_gzip(
        catalogue,
        (
            bank.line(
                dict(
                    index=i,
                    sha256=model.hashes[i],
                    instructions=prog,
                    first_note_id=first[i],
                    count=model.frequencies[i],
                    fallback=model.fallback.get(i),
                )
            )
            for i, prog in enumerate(model.programs)
        ),
    )
    save(
        stage / "fit.json",
        dict(
            bindings=pins,
            model_sha256=digest(stage / MODEL.name),
            programs_sha256=digest(catalogue),
            training_entries=len(entries),
            training_notes=len(links),
            training_note_fields=dict(occurrences),
            training_glyph_occurrences=sum(len(n) for _, _, n in links),
            distinct_programs=len(model.programs),
            slot_programs=len(model.fallback),
            distinct_linked_lemmata=len(model.lemmata),
            slot_training_links=slotted,
            slot_occurrences=slots,
            reconstructed_training_notes=len(links),
            prep_seconds=prep - start,
            fit_check_save_seconds=monotonic() - prep,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


def emit(stage, model, prior, rows, palette, fit):
    first_entry = {}
    for r in rows:
        first_entry.setdefault(r["headword"], r["entry_id"])
    cases = []
    members = set()
    with ZipFile(fields.PUBLIC / "fields.zip") as source_fields, ZipFile(
        stage / "pixels.zip", "w"
    ) as archive:
        for r in rows:
            lemma_raw = prior_cli.png(page.pack_reply(r["keys"], palette))
            field_raw = source_fields.read(r["field_png"] + ".png")
            donor_raw = source_fields.read(r["exchanged_png"] + ".png")
            source = native.store_png(archive, members, lemma_raw)
            f = native.store_png(archive, members, field_raw)
            d = native.store_png(archive, members, donor_raw)
            if (f, d) != (r["field_png"], r["exchanged_png"]):
                raise ValueError("Wrong field addresses")
            c = {
                k: r[k]
                for k in (
                    "id",
                    "entry_id",
                    "headword",
                    "index",
                    "ordinal",
                    "field_status",
                    "exchanged_status",
                    "donor_headword",
                )
            }
            c.update(
                source=source,
                field=f,
                exchanged_field=d,
                donor_entry_id=first_entry[r["donor_headword"]],
                arms={},
            )
            with Image.open(BytesIO(lemma_raw)) as lemma, Image.open(
                BytesIO(field_raw)
            ) as field, Image.open(BytesIO(donor_raw)) as donor:
                if (
                    page.read_reply(lemma)[0] != r["keys"]
                    or cli.field_keys(field)[0] != r["field"]
                    or cli.field_keys(donor)[0] != r["exchanged_field"]
                ):
                    raise ValueError("Incorrect production input pixels")
                for arm in cli.ARMS:
                    image, v = cli.write(model, lemma, field, arm, donor, prior)
                    raw = prior_cli.png(image)
                    with Image.open(BytesIO(raw)) as im:
                        keys = (
                            ()
                            if im.size == (32, 32) and im.getextrema() == (255, 255)
                            else page.read_note(im)[0]
                        )
                    if tuple(v["sequence"]) != keys:
                        raise ValueError("Incorrect native emission")
                    c["arms"][arm] = v | {
                        "png": native.store_png(archive, members, raw)
                    }
            orig = c["arms"]["learned"]
            swap = c["arms"]["slot_swap"]
            if (
                orig["program_index"] != swap["program_index"]
                or orig["slot_positions"] != swap["slot_positions"]
            ):
                raise ValueError("Fixed-program control changed selection")
            cases.append(c)
            if len(cases) % 200 == 0:
                print("Generated", len(cases), "of", len(rows), flush=True)
    if len({r["id"] for r in cases}) != len(rows):
        raise ValueError("Duplicate development clause")
    return dict(
        cases=cases,
        arms=cli.ARMS,
        distinct_pngs=len(members),
        pixels_sha256=digest(stage / "pixels.zip"),
        model_sha256=fit["model_sha256"],
        fit_sha256=digest(MODEL.parent / "fit.json"),
        program_catalogue_sha256=fit["programs_sha256"],
        bindings=fit["bindings"],
    )


def verify_seal(dest, fit, pins):
    seal = json.loads((dest / "freeze.json").read_bytes())
    if (
        seal["bindings"] != pins
        or seal["fit_sha256"] != digest(MODEL.parent / "fit.json")
        or seal["model_sha256"] != fit["model_sha256"]
        or set(seal["files"]) != {"emissions.json", "pixels.zip"}
        or any(digest(dest / k) != v for k, v in seal["files"].items())
    ):
        raise ValueError("Freeze mismatch")
    return digest(dest / "freeze.json")


@contextmanager
def owner():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Assign one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    with owner():
        signal.alarm(1200)
        pins = bindings()
        if not MODEL.parent.exists():
            with TemporaryDirectory(dir=MODEL.parent.parent) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                train(stage, pins)
                stage.rename(MODEL.parent)
        fit = json.loads((MODEL.parent / "fit.json").read_bytes())
        if (
            fit["bindings"] != pins
            or digest(MODEL) != fit["model_sha256"]
            or digest(MODEL.parent / "programs.jsonl.gz") != fit["programs_sha256"]
        ):
            raise ValueError("Existing fit mismatch")
        dest = WORK / "emission"
        if not dest.exists():
            left = 1200 - fit["prep_seconds"] - fit["fit_check_save_seconds"]
            if left < 1:
                raise RuntimeError("Production wall-time budget exhausted")
            signal.alarm(int(left))
            start = monotonic()
            model = cli.restore(MODEL)
            prior = prior_cli.restore(prior_cli.MODEL)
            rows, palette = fields.sources("dev")
            if len(rows) != 1026 or len({r["headword"] for r in rows}) != 365:
                raise ValueError("Incomplete development source adapter")
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp) / "emission"
                stage.mkdir()
                em = emit(stage, model, prior, rows, palette, fit)
                em.update(
                    restore_source_generate_seconds=monotonic() - start,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                save(stage / "emissions.json", em)
                save(
                    stage / "freeze.json",
                    dict(
                        bindings=pins,
                        model_sha256=fit["model_sha256"],
                        fit_sha256=em["fit_sha256"],
                        files={
                            n: digest(stage / n)
                            for n in ("emissions.json", "pixels.zip")
                        },
                    ),
                )
                stage.rename(dest)
        print("Authenticated freeze SHA-256", verify_seal(dest, fit, pins), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
