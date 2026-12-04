"""Compare sentence-vector ranking with exact and meaning-graded native translations."""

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
WRITER = EVIDENCE / "visual_sentence_translation"
REVIEW = EVIDENCE / "visual_sentence_translation_assessment"
PARTITION = EVIDENCE / "visual_translation_partition"
NAME = "Matching_a_sentence_and_writing_its_translation"
RECEIPT = EV / "sentence_translation_figure.json"


def material():
    result = read(REVIEW / "result.json")
    scores = read(REVIEW / "scores.json")
    totals = scores["domains"]["all"]
    freeze = read(WRITER / "freeze.json")
    require(file_hash(WRITER / "freeze.json") == scores["freeze_sha256"] == result["freeze_sha256"],
            "Ranks, reviews and translations use different freezes")
    for folder, files in ((WRITER, freeze["files"]), (REVIEW, result["files"])):
        for name, digest in files.items():
            require(file_hash(folder / name) == digest, "Archive differs: " + name)
    ranks = read(REVIEW / "rank_recount.json")
    require(ranks["scores_sha256"] == file_hash(REVIEW / "scores.json"), "Rank recount differs")
    readers = result["readers"]
    arms = ("genuine_free", "shuffled_free", "hybrid", "nearest", "lexical", "exchanged")
    whole = [readers["primary"]["arms"][arm]["all"]["stopped_whole"] for arm in arms]
    require(whole == [readers["secondary"]["arms"][arm]["all"]["stopped_whole"] for arm in arms],
            "Meaning counts differ between ballots")
    table = [
        ["Outcome", "Genuine", "Permuted", "Hybrid", "Nearest", "Lexical", "Swap"],
        ["Ranked reference first (256)", *[str(totals["ranks"][a]["strict_top1"])
                                             for a in ("genuine", "permuted")], *["—"] * 4],
        ["Exact translation (256)", *[str(totals["arms"][a]["exact"]) for a in arms]],
        ["Complete meaning (32)", *map(str, whole)],
    ]
    record = dict(file=NAME, table=table, score=file_hash(REVIEW / "result.json"), ballots=result["ballots"],
                  freeze=result["freeze_sha256"], ranks=file_hash(REVIEW / "rank_recount.json"),
                  exact=file_hash(REVIEW / "scores.json"), archive=result["files"]["specimens.zip"],
                  details=[], layout=dict(width=656, height=441, labels=[],
                                          table=dict(x=4, y=28, height=88,
                                                     columns=[204, 76, 81, 65, 75, 68, 79], size=13)),
                  notes="Panel b is the first exact genuine-only match in the full frozen source order. "
                        "Panel c is the first registered hybrid loss to nearest retrieval on the masked panel. "
                        "All inputs and complete native outputs come from the authenticated emission freeze. "
                        "Tatoeba source attributions accompany the article.")
    blobs = []
    label(record, "a   Identifying a translation among alternatives and writing it freely", 4, 0, True)
    label(record, "b   First exact wording gained with genuine vector targets", 4, 137, True)
    label(record, "c   First complete meaning lost when writing from neighbours", 4, 275, True)
    cases = read(WRITER / "emissions.json")["cases"]
    with gzip_open(REVIEW / "scores.jsonl.gz") as stream:
        ledger = {r["id"]: r for r in map(json.loads, stream)}
    gain = next(c for c in cases if ledger[c["id"]]["arms"]["genuine_free"]["exact"]
                and not ledger[c["id"]]["arms"]["shuffled_free"]["exact"])
    group = "first_loss_hybrid_vs_nearest"
    loss_id = readers["primary"]["first"][group]
    require(loss_id == readers["secondary"]["first"][group], "Readers disagree on the first loss")
    loss, = [c for c in cases if c["id"] == loss_id]
    record["exact_gain"] = gain["id"]
    record["meaning_loss"] = loss_id
    with ZipFile(WRITER / "pixels.zip") as raw, ZipFile(REVIEW / "specimens.zip") as specimens:
        for case, folder, rows in (
            (gain, "first_exact_genuine_only", (("source", "Chinese input", 177),
                ("genuine_free", "Genuine", 207), ("shuffled_free", "Permuted", 237))),
            (loss, group, (("source", "Chinese input", 314), ("genuine_free", "Genuine", 344),
                           ("hybrid", "Hybrid", 374), ("nearest", "Nearest", 404))),
        ):
            for role, title, y in rows:
                digest = case["source"] if role == "source" else case["arms"][role]["png"]
                data = raw.read(digest + ".png")
                require(sha(data) == digest, "Native strip differs from the record")
                if folder == group:
                    member = folder + "/" + role + ".png"
                    require(specimens.read(member) == data and result["specimen_pngs"][member] == digest,
                            "Masked specimen differs from the full freeze")
                else:
                    member = digest + ".png"
                label(record, title, 4, y)
                add_image(record, blobs, case["id"], member, data, 131, y - 4,
                          .74 if role == "source" else .62)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (21, 100), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
