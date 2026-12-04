"""Place the exact English reconstruction and the registered Chinese-input loss side by side in the article."""

from argparse import ArgumentParser
from gzip import open as gzip_open
import json
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
WRITER = EVIDENCE / "visual_ordered_translation"
REVIEW = EVIDENCE / "visual_ordered_translation_assessment"
NAME = "Reconstructing_English_and_translating_from_Chinese"
RECEIPT = EV / "ordered_translation_figure.json"
ENGLISH = EV / "ordered_translation_beefsteak_english.png"


def material():
    score = read(REVIEW / "scores.json")
    result = read(REVIEW / "meaning.json")
    freeze = read(WRITER / "freeze.json")
    require(score["freeze_sha256"] == result["freeze_sha256"] == file_hash(WRITER / "freeze.json"),
            "Scores and ballot are not bound to the same source-only freeze")
    for folder, files in ((WRITER, freeze["files"]), (REVIEW, result["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Bound release file differs: " + name)
    counts = score["cohorts"]["external"]["all"]
    readers = result["readers"]
    reviewed = readers["primary"]["arms"]["ordered"]["all"]
    require(reviewed["stopped_whole"] == readers["secondary"]["arms"]["ordered"]["all"]["stopped_whole"],
            "The two meaning scores differ")
    table = [
        ["Input and endpoint", "Correct", "Evaluated"],
        ["English image reconstructed exactly", str(counts["english_exact"]), str(counts["attachments"])],
        ["Chinese source translated exactly", str(counts["arms"]["ordered"]["exact"]), str(counts["sources"])],
        ["Chinese source translated in full meaning", str(reviewed["stopped_whole"]), str(reviewed["sources"])],
    ]
    record = dict(file=NAME, exact=file_hash(REVIEW / "scores.json"), score=file_hash(REVIEW / "meaning.json"),
                  ballots=result["ballots"], archive=result["files"]["specimens.zip"],
                  freeze=result["freeze_sha256"], table=table, details=[],
                  layout=dict(width=656, height=452, labels=[],
                              table=dict(x=4, y=28, height=87, columns=[400, 115, 133], size=13)),
                  notes="The English input and reconstructed strip in panel b are byte-identical. "
                        "The Chinese input and complete emitted English replies come from the original "
                        "source-only freeze. Panel c is the first masked loss to either earlier writer. "
                        "Tatoeba, CC BY 2.0 France. Source credits and addresses are given with the article.")
    blobs = []
    label(record, "a   Reconstruction and translation on fresh Mandarin sources", 4, 0, True)
    label(record, "b   First exact reconstruction from a supplied English image", 4, 131, True)
    label(record, "c   First complete translation lost to both earlier writers", 4, 282, True)
    with gzip_open(REVIEW / "external.jsonl.gz") as f:
        first = json.loads(f.readline())
    cases = read(WRITER / "emissions.json")["cases"]
    require(first["id"] == cases[0]["id"] == counts["first"]["english_exact"], "First example differs")
    english, = first["targets"]
    require(english["target_png"] == file_hash(ENGLISH) == english["reconstruction"]["png"]
            and english["reconstruction"]["stop"] == "eos", "Target and reconstruction differ")
    group = "first_loss_vs_hybrid"
    loss = readers["primary"]["first"][group]
    require(loss == readers["secondary"]["first"][group] == readers["primary"]["first"]["first_loss_vs_genuine_free"],
            "The registered paired loss differs")
    second, = [c for c in cases if c["id"] == loss]
    record.update(first_exact=first["id"], first_loss=loss, english_png=file_hash(ENGLISH))
    with ZipFile(WRITER / "pixels.zip") as raw, ZipFile(REVIEW / "specimens.zip") as specimens:
        for title, y, case, key, scale, member in (
            ("English input / output", 169, cases[0], english["target_png"], .52, ENGLISH.name),
            ("Chinese input", 201, cases[0], cases[0]["source"], .70, ""),
            ("Ordered writer", 234, cases[0], cases[0]["arms"]["ordered"]["png"], .52, ""),
            ("Chinese input", 322, second, second["source"], .70, group + "/source.png"),
            ("Ordered writer", 356, second, second["arms"]["ordered"]["png"], .39, group + "/ordered.png"),
            ("Earlier free writer", 390, second, second["arms"]["genuine_free"]["png"], .51, group + "/genuine_free.png"),
            ("Earlier hybrid", 424, second, second["arms"]["hybrid"]["png"], .51, group + "/hybrid.png"),
        ):
            data = ENGLISH.read_bytes() if member == ENGLISH.name else raw.read(key + ".png")
            require(sha(data) == key, "Input or output strip differs from its original")
            if member.startswith(group + "/"):
                require(specimens.read(member) == data and result["specimen_pngs"][member] == key,
                        "Masked loss differs from native output")
            label(record, title, 4, y)
            add_image(record, blobs, case["id"], member or key + ".png", data,
                      152 if member == ENGLISH.name else 143, y - 3, scale)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 100), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
