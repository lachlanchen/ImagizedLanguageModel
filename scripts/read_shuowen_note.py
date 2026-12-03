"""Look up a Shuowen page and ask the fitted visual reader which clause a note explains."""

import argparse
from pathlib import Path

from PIL import Image
import torch

from ilm.visual_lm.duan_page import MAX_NOTE, pack_note, pack_page, tile_key
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_commentary import MODEL, read_answer, restore


def entry_for(headword, ident=None):
    matches = [e for e in data.inputs(data.split_of(headword)) if e["char"] == headword]
    if ident is not None:
        matches = [e for e in matches if e["id"] == ident]
    if not matches:
        raise ValueError(
            f"No retained entry for {headword!r} with the supplied identifier"
        )
    if len(matches) > 1:
        raise ValueError(
            "Select an edition row using --entry from "
            + ", ".join(e["id"] for e in matches)
        )
    return matches[0]


def typed_note(text):
    text = data.normalize(text)
    if not 1 <= len(text) <= MAX_NOTE:
        raise ValueError(f"Supply 1 to {MAX_NOTE} visible glyphs")
    codes, bank, _, missing = data.make_palette([{"pairs": [("", text)]}])
    if missing:
        raise ValueError(
            "Unsupported glyphs in the selected typeface: "
            + ", ".join(x["codepoint"] for x in missing)
        )
    keys = tuple(tile_key(bank[codes[ch]]) for ch in text)
    return pack_note(keys, {tile_key(b): b for b in bank})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headword", required=True)
    p.add_argument(
        "--entry", help="Source identifier if the same headword has multiple entries"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Render a Chinese commentary note as ink")
    group.add_argument("--note-image", type=Path, help="Aligned 32-pixel note PNG")
    group.add_argument(
        "--note-number", type=int, help="One-based note in the retained source order"
    )
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    try:
        entry = entry_for(args.headword, args.entry)
        palette = data.load_palette()
        page = pack_page(entry["clauses"], palette)
        if args.note_number is not None:
            if not 1 <= args.note_number <= len(entry["notes"]):
                raise ValueError(
                    f"Choose a note number from 1 to {len(entry['notes'])}"
                )
            note = pack_note(entry["notes"][args.note_number - 1]["query"], palette)
        elif args.text is not None:
            note = typed_note(args.text)
        else:
            with Image.open(args.note_image) as image:
                if image.format != "PNG":
                    raise ValueError("Expected a note PNG")
                note = image.copy()
        index, reply = read_answer(restore(args.model), page, note)
    except ValueError as exc:
        p.error(str(exc))
    reply.save(args.output, format="PNG")
    print(f"{entry['id']} — selected clause {index + 1} of {len(entry['clauses'])}")


if __name__ == "__main__":
    main()
