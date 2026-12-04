"""Show the first retrospective changes from adding TLA dictionary spellings."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image, ImageOps

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
ASSESS = EVIDENCE / "tla_dictionary_reading_assessment"
NATIVE = EVIDENCE / "tla_dictionary_reading"
MODEL = ROOT / "models/tla_dictionary_reader"
NAME = "Reading_Egyptian_words_with_dictionary_spellings"
RECEIPT = ROOT / "publication/ilm-nature/evidence/tla_dictionary_figure.json"


def material():
    result = read(ASSESS / "result.json")
    frozen = read(NATIVE / "freeze.json")
    require(file_hash(NATIVE / "freeze.json") == result["freeze_sha256"], "Native release changed")
    for folder, files in ((NATIVE, frozen["files"]), (ASSESS, result["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Changed evidence file " + name)
    book = MODEL / "dictionary.json.gz"
    require(file_hash(book) == frozen["bindings"][str(book.relative_to(ROOT))], "Dictionary differs")
    with gzip.open(book, "rt") as stream:
        entries = defaultdict(list)
        for row in json.load(stream):
            entries[tuple(row["keys"])].append(row["entry"])
    forms = sorted(entries)
    table = [["Retrospective split", "Training only", "Dictionary", "Exact only", "Shuffled IDs"]]
    record = dict(file=NAME, score=file_hash(ASSESS / "result.json"), freeze=result["freeze_sha256"],
                  archive=result["files"]["specimens.zip"], details=[], specimens=[], table=table,
                  layout=dict(width=656, height=390, labels=[],
                              table=dict(x=4, y=28, height=66, columns=[170,124,124,112,118], size=14)),
                  notes="First retrospective gain and loss over the frozen nearest-training-spelling reader "
                        "on each split. Original complete native line, focal word and first closest dictionary "
                        "spelling. Editorial wording accompanies its dictionary ID. TLA, BBAW and SAW, CC BY-SA 4.0.")
    label(record, "a   Retrospective recovery of edition lemma IDs", 4, 0, True)
    label(record, "b   First retrospective gain and loss on each split", 4, 105, True)
    for x, header in ((4,"Complete Egyptian line"),(313,"Focal word"),(483,"Dictionary spelling")):
        label(record, header, x, 132)
    rows = ledger(ASSESS / "scores.jsonl.gz")
    cases = read(ASSESS / "specimens.json")
    blobs = []
    with ZipFile(ASSESS / "specimens.zip") as chosen, ZipFile(NATIVE / "pixels.zip") as raw:
        for split, title, top in (("dev","Development",163), ("test","Test",279)):
            stats = result["splits"][split]["unseen"]
            table.append([f"{title} ({stats['n']})",
                          *[str(stats["correct"][arm]) for arm in ("baseline","full","exact","shuffled")]])
            for i, kind in enumerate(("gain","loss")):
                case = cases[split][kind]
                first = next(r for r in rows if r["split"] == split and not r["known"]
                             and (r["baseline"] == r["gold"]) == (kind == "loss")
                             and (r["full"] == r["gold"]) == (kind == "gain"))
                require(all(case[k] == v for k,v in first.items()), "First paired transition differs")
                prefix = f"{split}/first_{kind}/"
                require(json.loads(chosen.read(prefix+"case.json")) == case, "Specimen metadata differs")
                form = forms[case["first_witness_index"]]
                require(entries[form] == case["witness_entries"] and case["tied_lemmas"] == [case["full"]],
                        "Dictionary witnesses differ")
                german = " / ".join(dict.fromkeys(w for e in entries[form] for w in e["german"]))
                row = case["line_id"].rsplit(":", 1)[1]
                y = top + 56*i
                label(record, f"{title} {kind} · {row}   {case['baseline']} → {case['full']}"
                      f"   Edition {case['gold']}   {german}", 4, y)
                for role, digest, x, maximum in (
                    ("source",case["source"],4,297),
                    ("focal",case["focal_png"],313,155),
                    ("dictionary",case["witness_png_sha256"],483,165),
                ):
                    member = prefix + role + ".png"
                    blob = chosen.read(member)
                    require(sha(blob) == digest, "Archived picture differs")
                    with Image.open(BytesIO(blob)) as im:
                        width = im.width
                        if role == "dictionary":
                            ink = ImageOps.invert(im.convert("L"))
                            keys = tuple(sha(ink.crop((j,0,j+32,32)).tobytes()) for j in range(0,width,32))
                            require(keys == form, "Dictionary sign pixels differ")
                        else:
                            require(raw.read(digest+".png") == blob, "Native source differs")
                    place_png(record["details"], blobs, case["id"], role, member, blob, x, y+20, min(.78,maximum/width))
                record["specimens"].append(dict(id=case["id"],split=split,kind=kind,baseline=case["baseline"],
                                                dictionary=case["full"],edition=case["gold"],wording=german,
                                                dictionary_distance=case["dictionary_distance"],
                                                training_distance=case["train_distance"]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (18,75), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
