"""Write an entire commentary PNG from a pictured lemma and a pictured spelling pair."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import pickle

from PIL import Image
from ilm.visual_lm import duan_page as page
from ilm.visual_lm.duan_spelling_program import ProgramWriter
from scripts import write_duan_glyph as prior_cli

ROOT = prior_cli.ROOT
MODEL = ROOT / "models/duan_spelling_program/writer.pkl"
ARMS = ("learned", "exchanged", "slot_swap", "lemma_only", "global", "prior")


def restore(path=MODEL):
    with Path(path).open("rb") as f:
        model = pickle.load(f)
    if not isinstance(model, ProgramWriter):
        raise ValueError("Incorrect program checkpoint")
    return model


def field_keys(image):
    if image.mode != "L":
        raise ValueError("Expected grayscale spelling field")
    if image.size == (32, 32) and image.getextrema() == (255, 255):
        return (), {}
    if image.size != (64, 32):
        raise ValueError("Expected a two-tile spelling field")
    keys, palette = page.read_reply(image)
    if len(keys) != 2:
        raise ValueError("Expected two visible spelling tiles")
    return keys, palette


def write(model, lemma, field, arm="learned", exchanged_field=None, prior=None):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if arm == "prior":
        if prior is None:
            raise ValueError("Missing prior checkpoint")
        answer, v = prior_cli.write(prior, lemma)
        return answer, dict(
            sequence=v["sequence"],
            stop=v["stop"],
            program_index=None,
            program_sha256=None,
            slot_positions=[],
            field_mode="none",
            selection_score=None,
        )
    keys, _ = page.read_reply(lemma)
    orig, pal = field_keys(field)
    rule = arm if arm in ("global", "lemma_only") else "learned"
    selection = payload = orig
    if arm in ("exchanged", "slot_swap"):
        if exchanged_field is None:
            raise ValueError("Missing exchanged field image")
        payload, pal = field_keys(exchanged_field)
        if arm == "exchanged":
            selection = payload
    index, num, den = model.select(keys, selection, rule)
    out, positions, mode = model.execute(index, payload)
    # Only copied positions may take their glyphs from outside the fitted literal inventory.
    ink = {k: pal[k] if k in pal else model.palette[k] for k in set(out)}
    image = page.pack_note(out, ink)
    return image, dict(
        sequence=out,
        stop="program_end",
        program_index=index,
        program_sha256=model.hashes[index],
        slot_positions=positions,
        field_mode=mode,
        selection_score=[num, den],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lemma", type=Path, required=True)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--exchanged-field", type=Path)
    p.add_argument("--arm", choices=ARMS, default="learned")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--prior", type=Path, default=prior_cli.MODEL)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with ExitStack() as stack:
        lemma = stack.enter_context(Image.open(args.lemma))
        field = stack.enter_context(Image.open(args.field))
        donor = (
            stack.enter_context(Image.open(args.exchanged_field))
            if args.exchanged_field
            else None
        )
        model = restore(args.model) if args.arm != "prior" else None
        prior = prior_cli.restore(args.prior) if args.arm == "prior" else None
        out, trace = write(model, lemma, field, args.arm, donor, prior)
    out.save(args.output, format="PNG")
    print(trace["stop"], len(trace["sequence"]), trace["field_mode"])


if __name__ == "__main__":
    main()
