"""Recover the paired neural writer plate from frozen CPU-readable evaluation files."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

ARMS = ("ordinary", "paired")
NAME = "Learning_from_paired_Wikipedia_revisions"
PUBLIC = ROOT / "references/evidence/discofuse_paired_writer/terminal"
EXAMPLES = PUBLIC / "examples"
INPUT = EV / "discofuse_neural_selection.json"
RECEIPT = EV / "discofuse_neural_article_figure.json"


def collect(folder):
    delivery = read(folder / "terminal-delivery.json")
    rank_path = folder / "witness-ranking/result.json"
    ranking = read(rank_path)
    arms = {}
    all_exact = {}
    for arm in ARMS:
        run = folder / arm
        finish = read(run / "complete.json")
        scored = run / "evaluation/result.json"
        raw = run / "evaluation/raw.zip"
        result = read(scored)
        terminal = delivery["arms"][arm]
        require(terminal["images_sha256"] == result["raw"] == file_hash(raw), "Raw archive differs")
        require(finish["weights_sha256"] == result["weights"] == terminal["sha256"] ==
                ranking["inputs"][arm]["weights"], "Weights differ")
        require(finish["reason"] == "final" and finish["elapsed_seconds"] == terminal["seconds"],
                "Incomplete or different fit")
        require(result["dev_digest"] == ranking["dev"] and result["measures"] == terminal["measurements"],
                "Wrong development sources or outcomes")
        cases = result["cases"]
        require([c["id"] for c in cases] == list(range(1000000, 1001024)), "Family order differs")
        wins = dict(both_prefer=0, both_bound=0, both_exact=0)
        exact = []
        with ZipFile(raw) as archive:
            for i, case in enumerate(cases):
                logs = case["sequence_logp"]
                preference = logs[0] > logs[1] and logs[3] > logs[2]
                require(preference == case["both_prefer"], "Conditional comparison differs")
                for side, page in enumerate(case["free"]):
                    stem = f"{i:04d}/{side}"
                    equal = archive.read(stem + "-answer.png") == archive.read(stem + "-target.png")
                    require((equal and page["stopped"]) == page["exact"], "Exact reply differs")
                exact.append(all(v["exact"] for v in case["free"]))
                wins["both_exact"] += exact[-1]
                wins["both_prefer"] += preference
                wins["both_bound"] += all(v["bound"] for v in case["free"])
        all_exact[arm] = exact
        require(all(result["measures"]["all"][k] == n for k, n in wins.items()), "Counts differ")
        arms[arm] = dict(scores=file_hash(scored), raw=result["raw"], weights=result["weights"],
                         finish=file_hash(run / "complete.json"), seconds=terminal["seconds"],
                         parameters=finish["parameters"], families=finish["families"],
                         sequences=finish["sequences"], development=result["dev_digest"],
                         counts=terminal["measurements"], ranking=ranking["summary"][arm])
    changes = list(zip(all_exact["ordinary"], all_exact["paired"], strict=True))
    counts = Counter(changes)
    samples = {}
    for label, outcome in [("gain", (False, True)), ("loss", (True, False))]:
        i = changes.index(outcome)
        items = {}
        for arm in ARMS:
            with ZipFile(folder / arm / "evaluation/raw.zip") as archive:
                for side in (0, 1):
                    for channel in ("source", "target", "answer"):
                        member = f"{i:04d}/{side}-{channel}.png"
                        dst = f"{side}-{arm if channel == 'answer' else channel}.png"
                        data = archive.read(member)
                        target = EXAMPLES / label / dst
                        require(target.read_bytes() == data, "Public sample differs from original run")
                        if arm == "paired" and channel != "answer":
                            continue
                        items[dst] = dict(arm=arm, member=member, sha256=sha(data))
        samples[label] = dict(id=1000000+i, index=i, items=items)
    record = dict(terminal=file_hash(folder / "terminal-delivery.json"), rank=file_hash(rank_path),
                  rank_protocol=ranking["protocol"], arms=arms, samples=samples,
                  exact_gains=counts[False, True], exact_losses=counts[True, False],
                  transfer_packet=delivery["transfer_packet_sha256"],
                  attribution="DiscoFuse Wikipedia, from Wikipedia contributors, CC BY-SA 3.0. "
                  "Rendered sources, mechanical word exchanges and generated revisions.")
    INPUT.write_text(json.dumps(record, indent=2) + "\n")


def material():
    data = read(INPUT)
    release = read(PUBLIC / "release.json")
    require(file_hash(PUBLIC / "held-images.zip") == release["archive_sha256"], "Public archive differs")
    for arm in ARMS:
        checks = data["arms"][arm]
        public = release["arms"][arm]
        require(checks["scores"] == file_hash(PUBLIC / (arm + ".json")) and
                (checks["raw"], checks["counts"], checks["seconds"]) ==
                (public["source_archive"], public["measures"], public["seconds"]), "Public results differ")
    for sample, desc in data["samples"].items():
        current = release["examples"][sample]
        require((desc["index"], desc["id"]) == (current["row"], current["id"]), "Case selection differs")
        for filename, item in desc["items"].items():
            side, channel = filename[:-4].split("-", 1)
            require(current["files"][int(side)][channel] == item["sha256"] + ".png", "Archive address differs")
            require(file_hash(EXAMPLES / sample / filename) == item["sha256"], "Original example differs")
    measurements = [data["arms"][arm]["counts"]["all"] for arm in ARMS]
    rows = [["Criterion on both versions", "Families", "Ordinary", "Paired"]]
    for title, key in [("Prefers its own reference", "both_prefer"), ("Edits placed as stipulated", "both_bound"),
                       ("Complete free replies exact", "both_exact")]:
        rows.append([title, str(measurements[0]["families"]), *[str(m[key]) for m in measurements]])
    labels = [["a   One epoch on one million families", 4, 0, 620, 22, 17, "heading"]]
    table = dict(x=4, y=28, height=99, columns=[292, 115, 114, 120], size=14)
    blobs, details = [], []
    for sample, title, y, heights in [
        ("gain", "b   First exact-pair gain  ·  Scandalous", 138, (41, 49, 67)),
        ("loss", "c   First exact-pair loss  ·  The governments in exile", 357, (42, 70, 53)),
    ]:
        labels.append([title, 4, y, 645, 23, 17, "heading"])
        y += 31
        for source, height in zip(("source", *ARMS), heights, strict=True):
            label = source.capitalize()
            name = f"0-{source}.png"
            blob = (EXAMPLES / sample / name).read_bytes()
            strip = compact_rows(blob)
            out = raw_png(strip)
            scale = min(1, 556 / strip.width, height / strip.height)
            info = data["samples"][sample]["items"][name]
            with Image.open(BytesIO(blob)) as original:
                details.append(dict(case=str(data["samples"][sample]["id"]), label=label,
                                    member=info["member"], archive=data["arms"][info["arm"]]["raw"],
                                    original_size=list(original.size), original_sha256=sha(blob),
                                    display_sha256=sha(out), box_css=[90, y, strip.width*scale, strip.height*scale]))
            labels.append([label, 4, y, 82, 22, 14, "axis"])
            blobs.append(out)
            y += height+7
    return dict(file=NAME, selection=file_hash(INPUT), table=rows, details=details,
                layout=dict(width=656, height=565, table=table, labels=labels),
                notes="First exact-family gain and first loss in frozen order. All pictured original "
                "sources and generated answers are complete. Only white spacing is reduced. "
                + data["attribution"]), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(33, 100))
    if build:
        with TemporaryDirectory(prefix="ilm-discourse-figure-") as folder:
            stage = Path(folder)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Published neural figure differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Extract the paper samples from both frozen runs")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    publish(not args.verify)
