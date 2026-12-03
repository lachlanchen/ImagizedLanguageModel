"""Bind the clause-splice manuscript material to the released native outputs."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.figure_finite_subject import authenticated
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import PAPER, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

FOLDER = ROOT / "references/evidence/clause_splice"
RECEIPT = ROOT / PAPER / "evidence/clause_splice_fit_figure.json"
ARMS = ("copy", "no_copy", "ordered", "boundary")


def png(archive, key):
    blob = archive.read(key + ".png")
    require(sha(blob) == key, f"Archive member differs: {key}")
    return blob


def clauses(archive, key):
    return [tuple(group) for group in groups_from_png(png(archive, key))]


def splice(words, plan, period):
    cut, resume, start, end = plan
    require(
        1 <= cut <= resume < len(words) and 0 <= start <= end <= resume,
        "Address outside the pictured source",
    )
    return [words[:cut] + (period,), words[start:end] + words[resume:]]


def reachable(words, targets, period):
    """Check the two required parts of an exact target directly in its word pixels."""
    first, second = targets
    cut = len(first) - 1
    if not 1 <= cut < len(words) or first != words[:cut] + (period,):
        return False
    for resume in range(cut, len(words)):
        opening = len(second) - (len(words) - resume)
        if not 0 <= opening <= resume or second[opening:] != words[resume:]:
            continue
        if any(
            words[start : start + opening] == second[:opening]
            for start in range(resume - opening + 1)
        ):
            return True
    return False


def fit_evidence():
    fit = read(FOLDER / "fit.json")

    def bound(name):
        path = FOLDER / name
        return authenticated(path, fit["bindings"][str(path.relative_to(ROOT))])

    prep = json.loads(bound("preparation.json"))
    locators = list(
        map(json.loads, gzip.decompress(bound("test.locators.jsonl.gz")).splitlines())
    )
    events = json.loads(
        authenticated(FOLDER / "emissions.json", fit["files"]["emissions.json"])
    )
    require(
        [r["id"] for r in events] == [r["id"] for r in locators]
        and len({r["id"] for r in events}) == len(events) == fit["held"],
        "Held count or release order differs",
    )
    require(
        (fit["training"], fit["held"])
        == tuple(prep["by_split"][k]["counts"]["admitted"] for k in ("train", "test")),
        "Training or test admission differs",
    )
    require(list(ARMS) == fit["arms"], "Expected four source-only conditions")
    weights = ROOT / "models/visual_clause_splice/model.pkl"
    require(
        len(authenticated(weights, fit["weights"])) == fit["model_bytes"],
        "Model size differs",
    )
    archive_path = FOLDER / "answers.zip"
    authenticated(archive_path, fit["files"]["answers.zip"])
    exact = {arm: Counter(first=0, second=0, joint=0, single_group=0) for arm in ARMS}
    reachable_ids, openings = [], 0
    band = fit["band"]
    with ZipFile(archive_path) as archive:
        (source,) = clauses(archive, band["source"])
        first, actual_second = clauses(archive, band["arms"]["copy"]["image"])
        period = first[-1]
        require(
            sha(period) == fit["period_sha256"],
            "Band final mark differs from stored literal",
        )
        for row in events:
            (words,) = clauses(archive, row["source"])
            targets = clauses(archive, row["reference_image"])
            valid = reachable(words, targets, period)
            require(
                valid == row["reachable"] == (row["reference_plan"] is not None),
                "Reference reachability differs",
            )
            if valid:
                require(
                    splice(words, row["reference_plan"], period) == targets,
                    "Incorrect reference witness",
                )
                reachable_ids.append(row["id"])
            plan = row["plan"]
            require(plan[3] - plan[2] == row["opening_words"], "Opening length differs")
            openings += plan[3] > plan[2]
            for arm in ARMS:
                saved = row["arms"][arm]
                output = clauses(archive, saved["image"])
                m1 = output[0] == targets[0]
                m2 = len(output) > 1 and output[1] == targets[1]
                joint = len(output) == 2 and m1 and m2
                require(
                    (m1, m2, joint, len(output))
                    == (
                        saved["first"],
                        saved["second"],
                        saved["joint"],
                        saved["groups"],
                    ),
                    "PNG and recorded exact counts differ",
                )
                exact[arm].update(
                    first=m1, second=m2, joint=joint, single_group=len(output) == 1
                )
                if arm in ("copy", "no_copy"):
                    action = plan if arm == "copy" else [plan[0], plan[1], 0, 0]
                    require(
                        output == splice(words, action, period),
                        "Emitted pixels disagree with predicted plan",
                    )
        require(
            openings == fit["opening_used"]
            and exact == fit["exact"]
            and len(reachable_ids) == fit["reachable"],
            "Held aggregate differs from fit",
        )
        predicted, witness = band["plan"], [9, 10, 0, 2]
        target_first, target_second = splice(source, witness, period)
        require(
            splice(source, predicted, period) == [first, actual_second]
            and target_first == first
            and target_second == (source[0], source[1]) + source[10:]
            and target_second != actual_second,
            "Band action differs from displayed comparison",
        )
        prior = ROOT / "references/evidence/finite_subject_writer"
        prior_fit = read(prior / "fit.json")
        prior_rows = json.loads(
            authenticated(
                prior / "emissions.json", prior_fit["files"]["emissions.json"]
            )
        )
        old = next(r for r in prior_rows if r["family"] == 33075)
        require(
            band["source"] == old["source"]
            and band["arms"]["ordered"]["image"] == old["arms"]["ordered"]["image"],
            "Band does not match earlier archived source and answer",
        )
        stems = {}
        for arm in ARMS:
            key = band["arms"][arm]["image"]
            blob = png(archive, key)
            a, b = clauses(archive, key)
            require(a == first, "First sentences differ in the band trial")
            with Image.open(BytesIO(blob)) as im:
                (split,) = [
                    y
                    for y in range(0, im.height, 32)
                    if im.crop((0, y, im.width, y + 32)).getextrema()[0] == 255
                ]
                box = [0, split + 32, im.width, im.height]
                strip = raw_png(im.crop(box))
            require(
                groups_from_png(strip) == [list(b)], "Second-sentence excerpt differs"
            )
            stems[arm] = dict(
                member=key + ".png",
                box_xyxy=box,
                compact_sha256=sha(raw_png(compact_rows(strip))),
            )
    return dict(
        fit=sha((FOLDER / "fit.json").read_bytes()),
        preparation=sha(bound("preparation.json")),
        emissions=fit["files"]["emissions.json"],
        archive=fit["files"]["answers.zip"],
        held=fit["held"],
        training=fit["training"],
        training_reachable=fit["training_reachable"],
        training_opening=fit["training_opening"],
        opening_used=openings,
        reachable_ids=reachable_ids,
        exact=exact,
        seconds=fit["fit_seconds"],
        model_bytes=fit["model_bytes"],
        weights=fit["weights"],
        band=dict(
            source=band["source"],
            predicted=predicted,
            witness=witness,
            second_sentences=stems,
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare the reconstructed fit material to its paper receipt",
    )
    args = parser.parse_args()
    record = fit_evidence()
    if args.verify:
        require(record == read(RECEIPT), "Paper fit receipt differs")
    else:
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"Verified {record['held']} native four-arm comparisons and the band specimen."
    )
