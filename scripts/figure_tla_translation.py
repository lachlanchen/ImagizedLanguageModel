"""Trace complete TLA test replies and editorial German references into a native figure."""

from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
WRITER = EVIDENCE / "tla_translation"
REVIEW = EVIDENCE / "tla_translation_assessment"
DATA = EVIDENCE / "tla_translation_data_64"
NAME = "Translating_hieroglyphs_by_editing_a_German_example"
RECEIPT = EV / "tla_translation_figure.json"


def material():
    grades = read(REVIEW / "result.json")
    exact = read(REVIEW / "exact.json")
    recount = read(REVIEW / "recount.json")
    freeze = read(WRITER / "freeze.json")
    require(exact["native_sha256"] == file_hash(WRITER / "freeze.json") and
            grades["exact_sha256"] == file_hash(REVIEW / "exact.json"), "Frozen scores differ")
    for name, digest in freeze["files"].items():
        require(file_hash(WRITER / name) == digest, "Emission file differs")
    for field, name in (("result_sha256", "result.json"), ("addresses_sha256", "specimens.json"),
                        ("specimens_sha256", "specimens.zip")):
        require(file_hash(REVIEW / name) == recount[field], "Recount differs: " + name)

    table = [["Complete meaning, both readers", "Development (24)", "Test (24)"]]
    for title, arm in (("Editor / intact retrieval / shuffled edit", "learned"),
                       ("Exchanged source", "exchanged"), ("Pictured Qwen", "qwen")):
        row = [title]
        for split in ("dev", "test"):
            first = grades["reviewers"]["primary"][split]["arms"]
            second = grades["reviewers"]["secondary"][split]["arms"]
            require(first[arm]["stopped_whole"] == second[arm]["stopped_whole"], "Readers differ")
            require(exact["cohorts"][split]["counts"]["learned"]["changed"] == 0, "Applied edit")
            row.append(str(first[arm]["stopped_whole"]))
        table.append(row)
    chosen = read(REVIEW / "specimens.json")["test"]
    require(chosen["first_gain"] is None and chosen["first_loss"] is None, "Found a transition against nearest")
    cases = {c["id"]: c for c in read(WRITER / "test_emissions.json")["cases"]}
    record = dict(file=NAME, exact=file_hash(REVIEW / "exact.json"), score=recount["result_sha256"],
                  freeze=exact["native_sha256"], archive=recount["specimens_sha256"],
                  recount=file_hash(REVIEW / "recount.json"), specimens={}, table=table, details=[],
                  layout=dict(width=656, height=398, labels=[],
                              table=dict(x=4, y=27, height=88, columns=[376,144,128], size=13)),
                  notes="Original TLA segmented source, complete retrieved answer and editorial German. "
                        "First credited reply and first miss on the TEST panel in release order. "
                        "The last reference wraps at a word boundary. TLA, BBAW and SAW, CC BY-SA 4.0.")
    label(record, "a   Complete German translations on independently reserved passages", 4, 0, True)
    blobs = []
    with ZipFile(REVIEW / "specimens.zip") as selected, ZipFile(WRITER / "test_pixels.zip") as emitted, \
            ZipFile(DATA / "test.sources.zip") as sources:
        for kind, title, y in (("first_whole", "b   First credited test reply", 133),
                               ("first_miss", "c   First test miss", 253)):
            spec = chosen[kind]
            ident = spec["id"]
            case = cases[ident]
            arms = case["arms"]
            require(arms["learned"]["png"] == arms["nearest"]["png"] == arms["shuffled"]["png"] and
                    len(spec["references"]) == 1, "Test specimen differs")
            record["specimens"][kind] = dict(id=ident, training=arms["learned"]["training_id"],
                                             reference=spec["references"][0])
            label(record, title, 4, y, True)
            for channel, subtitle, offset in (("source", "Hieroglyphs", 29), ("learned", "German reply", 56),
                                              ("reference_1", "Editorial German", 83)):
                member = spec["paths"][channel]
                data = selected.read(member)
                if channel == "source":
                    require(case["source"] == sha(data) and data == sources.read(case["source"] + ".png"),
                            "Source strip differs")
                if channel == "learned":
                    require(data == emitted.read(arms[channel]["png"] + ".png"), "Native output differs")
                wrap = 30 if kind == "first_miss" and channel == "reference_1" else None
                scale = .48 if channel == "reference_1" else .58
                label(record, subtitle, 4, y + offset)
                add_image(record, blobs, ident, member, data, 135, y + offset - 2, scale, wrap)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (18, 100), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
