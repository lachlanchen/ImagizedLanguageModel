"""Build the native refinement comparison from frozen Chinese inputs and English answers."""

from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

BASE = ROOT / "references/evidence"
WRITER = BASE / "visual_word_translation"
REVIEW = BASE / "visual_word_translation_assessment"
NAME = "Refining_a_translation_in_whole_word_images"
RECEIPT = EV / "word_image_translation_figure.json"


def material():
    score = read(REVIEW / "scores.json")
    meaning = read(REVIEW / "meaning.json")
    freeze = read(WRITER / "freeze.json")
    require(score["freeze_sha256"] == meaning["freeze_sha256"] == file_hash(WRITER / "freeze.json"),
            "Assessment and emissions differ")
    for folder, bindings in ((WRITER, freeze["files"]), (REVIEW, meaning["files"])):
        for name, digest in bindings.items():
            require(file_hash(folder / name) == digest, "File differs from freeze: " + name)

    primary = meaning["readers"]["primary"]
    secondary = meaning["readers"]["secondary"]
    arms = ("four_step", "one_step", "permuted_ink", "exchanged", "ordered", "genuine_free")
    table = [["Meaning on 32 sources", "Four", "One", "Reassigned", "Swap", "Ordered", "Free"]]
    for title, reader, key in (("Whole, both readers", primary, "stopped_whole"),
                               ("Partial, reader A", primary, "partial_yes"),
                               ("Partial, reader B", secondary, "partial_yes")):
        counts = [reader["arms"][arm]["all"].get(key, 0) for arm in arms]
        table.append([title, *map(str, counts)])
    require(table[1][1:] == [str(secondary["arms"][arm]["all"]["stopped_whole"]) for arm in arms],
            "Whole judgments differ between readers")

    cases = read(WRITER / "emissions.json")["cases"]
    changed = [c for c in cases if c["arms"]["one_step"]["png"] != c["arms"]["four_step"]["png"]]
    group = "first_loss_vs_genuine_free"
    loss_id = primary["first"][group]
    loss, = [c for c in cases if c["id"] == loss_id]
    require(loss_id == secondary["first"][group], "Registered losses differ")
    require(loss["arms"]["one_step"]["png"] == loss["arms"]["four_step"]["png"],
            "One and four passes differ on the loss")
    record = dict(file=NAME, table=table, details=[], score=file_hash(REVIEW / "meaning.json"),
                  exact=file_hash(REVIEW / "scores.json"), freeze=meaning["freeze_sha256"],
                  ballots=meaning["ballots"], archive=meaning["files"]["specimens.zip"],
                  changed=len(changed), first_change=changed[0]["id"], first_loss=loss_id,
                  layout=dict(width=656, height=396, labels=[],
                              table=dict(x=4, y=26, height=85, columns=[201, 67, 62, 94, 65, 82, 77], size=13)),
                  notes="All displayed strips are original PNGs. Panel b uses the first change between passes "
                        "in release order. Panel c uses the sole registered whole-meaning loss to the earlier "
                        "free writer. Tatoeba sentences 1699043 and 1646771 by fengli, CC BY 2.0 France.")
    label(record, "a   Complete translations and replies with some source content", 4, 0, True)
    label(record, "b   First translation changed by refinement", 4, 133, True)
    label(record, "c   Only complete translation lost to the earlier free writer", 4, 282, True)
    blobs = []
    with ZipFile(WRITER / "pixels.zip") as raw, ZipFile(REVIEW / "specimens.zip") as selected:
        for case, name, title, y, scale in (
            (changed[0], "source", "Chinese input", 161, .66),
            (changed[0], "one_step", "One pass", 191, .56),
            (changed[0], "four_step", "Four passes", 221, .56),
            (changed[0], "permuted_ink", "Reassigned features", 251, .47),
            (loss, "source", "Chinese input", 307, .66),
            (loss, "four_step", "One and four passes", 338, .56),
            (loss, "genuine_free", "Earlier free writer", 369, .56),
        ):
            digest = case["source"] if name == "source" else case["arms"][name]["png"]
            member = digest + ".png"
            data = raw.read(member)
            require(sha(data) == digest, "Native strip digest differs")
            if case["id"] == loss_id:
                member = group + "/" + name + ".png"
                require(selected.read(member) == data == raw.read(meaning["specimen_pngs"][member] + ".png"),
                        "Registered specimen differs")
            label(record, title, 4, y)
            add_image(record, blobs, case["id"], member, data, 147, y - 3, scale)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (19, 97), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
