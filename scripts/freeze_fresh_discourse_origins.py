"""Generate the three released arms and commit a shuffled pixel-identity review packet."""

import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from ilm.visual_lm.discourse_actions import BREAK, STOP, WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.reason_passage import PassageReader
from scripts.evaluate_discourse_twins import load as load_writer
from scripts.evaluate_visual_boundary_origins import check_page
from scripts.evaluate_visual_clause_split import (
    Readback,
    check,
    digest,
    file_hash,
    load,
    picture,
    raster,
    read_runs,
    tokens,
    write_json,
)
from scripts.natural_reason_data import QUESTION, glyph, page
from scripts.prepare_fresh_discourse_origins import (
    LICENSE,
    OUT,
    REG,
    REG_HASH,
    ROOT,
    WORK,
)
from scripts.release_discourse_twins import pixel_id
from scripts.test_discourse_terminal_ink import encoded, endings

ROSTER_HASH = "643f142bd4afaf4717add2561f8ff3bbd6a744cf9bb7e93e0f21696f941c3e05"
PAIRED = ROOT / "models/discofuse_visual_twins/paired"
READER = ROOT / "models/visual_reason_passage/contextual.npz"
PINS = {
    REG: REG_HASH,
    OUT / "sources.json": ROSTER_HASH,
    ROOT
    / "scripts/test_discourse_terminal_ink.py": "6c6ac962cc49fd91233208b3b7dfe2170afe38d492bceb6dd79ead4aedf5ed93",
    PAIRED
    / "complete.json": "ca501ecd9e87d18535ccfe36a66187c439135ddf65f77725cd0db71366e68c09",
    READER: "c943f3f56e55b50e84f2b06384372addc5fd19637cf5eeb086a8cae384c54e06",
}


def write_arm(model, index, supplied):
    words = [w for row in read_runs(raster(supplied)) for w in row]
    if not words:
        return [], dict(stopped=False, steps=0, trace=[], logp=[])
    ids = [index.read_word(w) for w in words]
    groups, trace = model.generate(ids, index.features_for(ids), index, max_steps=100)
    if (
        trace["steps"] != len(trace["trace"])
        or trace["stopped"] != (trace["trace"][-1] == STOP)
        or len(groups) != 1 + trace["trace"].count(BREAK)
    ):
        raise ValueError("Inconsistent motor trace")
    return [[index.word_ink(w) for w in group] for group in groups], trace


def optical_answer(blob, groups, decoder, context):
    # Preserve empty breaks as printed, including pure whitespace frames.
    if read_runs(raster(blob)) != read_runs(render_answer(groups)):
        raise ValueError("Rendered answer changed")
    actual = iter(w for line in read_runs(raster(blob)) for w in line)
    reconstructed = [[next(actual) for _ in g] for g in groups]
    if reconstructed != groups or next(actual, None) is not None:
        raise ValueError("Word images failed readback")
    spellings = []
    for group in reconstructed:
        parts = []
        for w in group:
            try:
                parts.extend(decoder.decode([[w]], context))
            except ValueError:
                parts.append("⟦unresolved-word-image⟧")
        spellings.append(" ".join(parts))
    if all("⟦unresolved-word-image⟧" not in s for s in spellings):
        if pixel_id(encoded(render_answer([tokens(s) for s in spellings]))) != pixel_id(
            blob
        ):
            raise ValueError("Optical text failed to reproduce answer pixels")
    return spellings


def archive(path, blobs):
    # Hash-sorted members and constant header time avoid leaking generation order.
    from zipfile import ZipInfo

    with ZipFile(path, "w") as z:
        for key, data in sorted(blobs.items()):
            z.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)


@torch.inference_mode()
def freeze(stage):
    for path, sha in PINS.items():
        check(path, sha)
    rows = load(OUT / "sources.json")["sources"]
    reader = PassageReader(READER)
    writer = load_writer(PAIRED, "cpu")
    index = WordImages.from_motors(PAIRED / "motors.zip")
    marks = tuple(glyph(c) for c in ".?!")
    if marks[0] != index.tiles[index.edits.period].tobytes():
        raise ValueError("Terminal mark differs from motor bank")
    q = encoded(picture(tokens(QUESTION)))
    decoder = Readback(
        [{"text": r["head"] + " " + r["source"]} for r in rows] + [{"text": QUESTION}]
    )
    if decoder.decode(read_runs(raster(q)), QUESTION) != [QUESTION]:
        raise ValueError("Question pixels changed")
    masked, ledger = {}, []
    public_images, input_images = {}, {}

    def put(store, blob):
        member = digest(blob) + ".png"
        store[member] = blob
        return member

    for r in rows:
        src = encoded(page(r))
        check_page(src, dict(**r, case=r["row"]))
        lines = read_runs(raster(src))
        context = r["head"] + " " + r["source"]
        optical_page = decoder.decode([lines[0], sum(lines[1:], [])], context)
        if optical_page != [" ".join(s.split()) for s in (r["head"], r["source"])]:
            raise ValueError("Page did not reproduce optical text")
        selection, (lo, hi) = reader.answer(raster(src), raster(q))
        if selection != sum(lines[1:], [])[lo : hi + 1]:
            raise ValueError("Reader selection changed source words")
        native = encoded(render_answer([selection]))
        variants = (
            endings(tuple(selection), marks)
            if selection
            else dict(native=(), detached=())
        )
        for arm in ("reader", "native", "detached"):
            if arm == "reader":
                answer, groups, trace, supplied = native, [selection], None, None
            else:
                supplied = (
                    native if arm == "native" else encoded(picture(variants[arm]))
                )
                groups, trace = write_arm(writer, index, supplied)
                answer = encoded(render_answer(groups))
            spelling = optical_answer(answer, groups, decoder, context)
            key = tuple(pixel_id(b) for b in (src, q, answer))
            if key not in masked:
                masked[key] = dict(
                    id=secrets.token_hex(10),
                    page=put(public_images, src),
                    question=put(public_images, q),
                    answer=put(public_images, answer),
                    page_reading=optical_page,
                    question_reading=QUESTION,
                    answer_reading=spelling,
                )
            named = masked[key]
            ledger.append(
                dict(
                    row=r["row"],
                    family=r["family"],
                    arm=arm,
                    id=named["id"],
                    source=named["page"],
                    question=named["question"],
                    answer=named["answer"],
                    reader_span_inclusive=[int(lo), int(hi)],
                    group_lengths=list(map(len, groups)),
                    supplied=put(input_images, supplied)
                    if supplied is not None
                    else None,
                    trace=trace,
                )
            )
    records = list(masked.values())
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Opaque ID collision")
    secrets.SystemRandom().shuffle(records)
    archive(stage / "review.zip", public_images)
    archive(stage / "writer_inputs.zip", input_images)
    write_json(
        stage / "packet.json",
        dict(
            attribution=LICENSE,
            review_zip=file_hash(stage / "review.zip"),
            records=records,
        ),
    )
    write_json(
        stage / "mapping.json",
        dict(
            roster_sha256=ROSTER_HASH,
            packet_sha256=file_hash(stage / "packet.json"),
            inputs_sha256=file_hash(stage / "writer_inputs.zip"),
            ledger=ledger,
        ),
    )
    write_json(
        stage / "freeze.json",
        dict(
            files={
                f: file_hash(stage / f)
                for f in (
                    "review.zip",
                    "packet.json",
                    "writer_inputs.zip",
                    "mapping.json",
                )
            },
            pins={str(p.relative_to(ROOT)): d for p, d in PINS.items()},
            sources=len(rows),
            unique_triples=len(records),
            emissions=len(ledger),
            unresolved_readback_words=sum(
                s.count("⟦unresolved-word-image⟧")
                for r in records
                for s in r["answer_reading"]
            ),
        ),
    )
    for name in ("mapping.json", "writer_inputs.zip"):
        (stage / name).replace(WORK / name)
    for name in ("review.zip", "packet.json", "freeze.json"):
        (stage / name).replace(OUT / name)
    print(f"Sealed {len(records)} masked items for {len(rows)} families")


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU core")
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Packet already sealed")
    with TemporaryDirectory(dir=WORK) as tmp:
        freeze(Path(tmp))
