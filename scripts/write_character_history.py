"""Answer a printed question about a structured page or a character in the local historical catalogue."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import torch

from ilm.visual_lm.pictured_cues import PicturedCues
from ilm.visual_lm.dictionary_stream import read_strip, strip
from scripts.train_sourced_history import DB, KEYS, ROOT, pixels, rows, values
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load


def lookup_page(character, entry, database):
    entries = rows(headword=character, database=database)
    if not entries and len(character) == 1:
        # Preserve exact headword precedence. Match only spellings that the
        # catalogue explicitly attaches to this particular entry.
        sql = """SELECT headword, entry_id FROM entry
                 WHERE json_extract(fields,'$.traditional') = ?
                    OR json_extract(fields,'$.simplified') = ?
                 ORDER BY headword, entry_id"""
        uri = Path(database).resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            aliases = db.execute(sql, (character, character)).fetchall()
        for headword, eid in aliases:
            entries.extend(r for r in rows(headword=headword, database=database) if r["entry"] == eid)
    if entry:
        entries = [r for r in entries if r["entry"] == entry]
    if not entries:
        raise ValueError(
            f"No usable local historical entry for {character!r}"
            + (f" with id {entry}" if entry else "")
        )
    if len(entries) > 1:
        choices = ", ".join(f"{r['head']} ({r['entry']})" for r in entries)
        raise ValueError(f"Choose a catalogue headword with --character and entry ID with --entry: {choices}")
    r = entries[0]
    headword = r["head"]
    vals = values(r)
    order = sorted(
        (j for j, v in enumerate(vals) if v is not None),
        key=lambda j: sha256(f"{headword}|key|{j}".encode()).digest(),
    )
    image = pack_page(
        pixels(headword), [pixels(KEYS[j]) for j in order], [vals[j] for j in order]
    )
    info = dict(
        headword=headword, entry=r["entry"], specimens=r["labels"], meaning=r["gloss"]
    )
    if character != headword:
        info["requested_character"] = character
    return image, info


def main():
    defaults = ROOT / "models/page_inventory"
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--character", help="Look up this headword in the local source catalogue"
    )
    source.add_argument(
        "--page", type=Path, help="Use a supplied row-aligned page image"
    )
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--question", type=Path, help="Input 32-pixel question strip")
    q.add_argument("--question-text", help="Render this question before inference")
    p.add_argument(
        "--entry", help="Dictionary entry ID for a headword with multiple entries"
    )
    p.add_argument("--database", type=Path, default=DB)
    p.add_argument("--weights", type=Path, default=defaults / "inventory.safetensors")
    p.add_argument(
        "--reader", choices=["calibrated", "fragments", "direct"], default="calibrated"
    )
    p.add_argument(
        "--modifier-model",
        type=Path,
        help="Use a fitted optical modifier reader to choose the calibrated cue",
    )
    p.add_argument(
        "--normalize-question-face", action="store_true",
        help="Match aligned input ink to the cue bank before selecting an instruction",
    )
    p.add_argument("--cue-bank", type=Path, default=defaults / "pictured_cues.npz")
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the inputs, raw reply and provenance",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        help="Writer-specific cue selection (defaults to the file beside the weights)",
    )
    a = p.parse_args()
    if a.calibration and a.reader != "calibrated":
        p.error("--calibration requires --reader calibrated")
    if a.modifier_model and a.reader != "calibrated":
        p.error("--modifier-model requires calibrated cues")
    if a.normalize_question_face and a.reader == "direct":
        p.error("--normalize-question-face requires a cue-based reader")
    if a.entry and not a.character:
        p.error("--entry requires --character")
    if a.output.exists():
        p.error("Output directory already exists")
    torch.set_num_threads(1)
    info = {}
    if a.page:
        page = a.page.read_bytes()
        info["page_sha256"] = sha256(page).hexdigest()
    else:
        try:
            image, info = lookup_page(a.character, a.entry, a.database)
        except ValueError as exc:
            p.error(str(exc))
        buf = BytesIO()
        image.save(buf, format="PNG")
        page = buf.getvalue()
    _, keys, vals = read_page(BytesIO(page))
    request = read_strip(a.question) if a.question else pixels(a.question_text)
    if not len(request):
        p.error("The question must contain at least one glyph")
    reader_input = request
    if a.normalize_question_face:
        from scripts.normalize_history_question import normalize_question

        reader_input = normalize_question(request, a.cue_bank)
        info["normalized_question_cells_changed"] = int(
            (reader_input != request).any(axis=(1, 2)).sum()
        )
    cue = reader_input
    info["reader"] = a.reader
    if a.reader != "direct":
        router = PicturedCues(a.cue_bank)
        if a.modifier_model:
            from ilm.visual_lm.modifier_reader import ModifierReader

            reader = ModifierReader.load(a.modifier_model)
            idx, score = reader.locate(reader_input)
            info["modifier_model_sha256"] = sha256(
                a.modifier_model.read_bytes()
            ).hexdigest()
            info["modifier_mode"] = reader.mode
            info["selected_logit"] = score[idx]
        else:
            idx, score = router.locate(reader_input)
            info["similarity"] = score[idx]
        candidates = router.cues
        slot = 0
        if a.reader == "calibrated":
            calibration = a.calibration or a.weights.with_name(
                a.weights.stem + "-cues.json"
            )
            binding = json.loads(calibration.read_text())
            if (
                binding["weights"] != sha256(a.weights.read_bytes()).hexdigest()
                or binding["bank"] != sha256(a.cue_bank.read_bytes()).hexdigest()
            ):
                p.error(
                    "Cue calibration belongs to different weights or a different question bank"
                )
            candidates = router.select(binding["indices"])
            slot = binding["indices"][idx]
            info["calibration_sha256"] = sha256(calibration.read_bytes()).hexdigest()
        cue = candidates[idx]
        info.update(
            cue_group=idx,
            cue_within_group=slot,
            cue_bank_sha256=sha256(a.cue_bank.read_bytes()).hexdigest(),
        )
    y, trace = load(a.weights).write(cue, keys, vals)
    info.update(
        weight_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        actions=trace,
        cells=len(y),
        stopped=trace[-1] == 0,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "reply"
        stage.mkdir()
        (stage / "page.png").write_bytes(page)
        strip(request).save(stage / "question.png")
        if a.normalize_question_face:
            strip(reader_input).save(stage / "normalized-question.png")
        if a.reader != "direct":
            strip(cue).save(stage / "selected-cue.png")
        if len(y):
            strip(y).save(stage / "answer.png")
        (stage / "reading.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n"
        )
        stage.rename(a.output)
    print(f"{len(y)} cells, stopped={info['stopped']}, files in {a.output}")


if __name__ == "__main__":
    main()
