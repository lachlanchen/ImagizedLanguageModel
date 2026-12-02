"""Check optical reachability and collect a blinded paired assessment of revised answers."""

from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.discourse_actions import WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.fit_visual_spans import Images
from scripts.natural_reason_data import runs
from scripts.train_discourse_twins import DATA, ROOT, digest, save_json, single_owner

WORK = ROOT / "artifacts/authored_split_pairs"
PUBLIC = ROOT / "references/evidence/authored_split_quality"
PLAN = ROOT / "references/authored_split_quality_protocol.md"
JOIN = ROOT / "references/evidence/authored_split_pairs/result.json"
ARMS = ("automatic", "revision")


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    if (PUBLIC / "preparation.json").exists():
        raise FileExistsError(PUBLIC / "preparation.json")
    if digest(WORK / "pairs.jsonl") != read(JOIN)["local_manifest_sha256"]:
        raise ValueError("Training join changed")
    pairs = [
        r
        for r in map(json.loads, (WORK / "pairs.jsonl").read_text().splitlines())
        if r["same_ink"] and r["different_answer"]
    ]
    if len(set(r["family"] for r in pairs)) != len(pairs) or len(pairs) != 2141:
        raise ValueError("Expected one revision per matched family")
    pairs.sort(
        key=lambda r: sha256(
            ("ilm|natural-split-quality|1|" + r["wiki_sha256"]).encode()
        ).digest()
    )
    motor = WordImages(DATA)
    bank = set(motor.bank_routes)
    counts = {a: Counter() for a in ARMS}
    masked, selected, roster = [], [], []
    with TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        with ZipFile(stage / "sample.zip", "w") as z:
            imgs = Images(z)
            for i, r in enumerate(pairs):
                src = runs(r["original"])
                if src != runs(r["revision_input"]):
                    raise ValueError("Source pixels disagree")
                local = {v for w in src for v in motor.variants(motor.read_word(w))}
                rec = {
                    k: r[k]
                    for k in (
                        "family",
                        "disco_offset",
                        "disco_bytes",
                        "disco_sha256",
                        "wiki_line",
                        "wiki_offset",
                        "wiki_bytes",
                        "wiki_sha256",
                    )
                }
                accessible = {}
                choices = {}
                for arm in ARMS:
                    try:
                        groups = [runs(s) for s in r[arm]]
                    except ValueError as error:
                        if "font" not in str(error):
                            raise
                        groups = None
                    ok = bool(groups and all(groups))
                    missing = None
                    if ok:
                        missing = sum(
                            1
                            for group in groups
                            for w in group
                            if (w_id := motor.read_word(w)) not in bank
                            and w_id not in local
                        )
                        counts[arm]["words"] += sum(map(len, groups))
                        counts[arm]["missing_words"] += missing
                    else:
                        counts[arm]["unrenderable_or_empty"] += 1
                    accessible[arm] = ok and missing == 0
                    counts[arm]["reachable_pairs"] += int(accessible[arm])
                    rec[arm] = dict(reachable=accessible[arm], missing_words=missing)
                    if i < 24:
                        token = sha256(
                            (str(r["family"]) + "|" + str(r[arm])).encode()
                        ).hexdigest()[:20]
                        image = None
                        if ok:
                            image = imgs.add(render_answer(groups))
                            if read_answer(z.read(image + ".png")) != groups:
                                raise ValueError(
                                    "Masked reading disagrees with native words or breaks"
                                )
                        masked.append(
                            dict(
                                id=token,
                                source=r["original"],
                                answer=r[arm],
                                renderable=ok,
                                image=image,
                            )
                        )
                        choices[arm] = dict(id=token, reachable=accessible[arm])
                roster.append(rec)
                if i < 24:
                    sid = imgs.add(picture(src))
                    with Image.open(BytesIO(z.read(sid + ".png"))) as im:
                        if sum(read_runs(im), []) != src:
                            raise ValueError("Source readback failed")
                    selected.append(
                        dict(family=r["family"], source=sid, choices=choices)
                    )
        with (stage / "candidates.jsonl.gz").open("wb") as stream, gzip.GzipFile(
            filename="", mode="wb", fileobj=stream, mtime=0
        ) as gz:
            for rec in roster:
                gz.write((json.dumps(rec, separators=(",", ":")) + "\n").encode())
        save_json(stage / "panel.json", sorted(masked, key=lambda r: r["id"]))
        save_json(
            stage / "preparation.json",
            dict(
                families=len(pairs),
                counts=counts,
                both_reachable=sum(
                    all(r[a]["reachable"] for a in ARMS) for r in roster
                ),
                selected=selected,
                join=digest(JOIN),
                protocol=digest(PLAN),
                code=digest(Path(__file__)),
                files={
                    n: digest(stage / n)
                    for n in ("panel.json", "sample.zip", "candidates.jsonl.gz")
                },
            ),
        )
        for n in (
            "panel.json",
            "sample.zip",
            "candidates.jsonl.gz",
            "preparation.json",
        ):
            (stage / n).replace(PUBLIC / n)
    print(json.dumps(counts), len(masked))


def score():
    out = PUBLIC / "result.json"
    if out.exists():
        raise FileExistsError(out)
    prep = read(PUBLIC / "preparation.json")
    if any(digest(PUBLIC / n) != h for n, h in prep["files"].items()):
        raise ValueError("Prepared evidence changed")
    ids = {r["id"] for r in read(PUBLIC / "panel.json")}
    reviews = []
    for n, h in read(PUBLIC / "frozen_reviews.json").items():
        if digest(PUBLIC / n) != h:
            raise ValueError("Changed review")
        rows = read(PUBLIC / n)
        by_id = {r["id"]: r for r in rows}
        if (
            set(by_id) != ids
            or len(rows) != 48
            or any(
                not r["note"].strip()
                or any(not isinstance(r[k], bool) for k in ("grammar", "meaning"))
                for r in rows
            )
        ):
            raise ValueError("Incomplete review")
        reviews.append(by_id)
    if len(reviews) != 2:
        raise ValueError("Require both reviews")
    counts = Counter()
    by_arm = {a: Counter() for a in ARMS}
    for family in prep["selected"]:
        passed = {}
        for a, choice in family["choices"].items():
            grades = [rev[choice["id"]] for rev in reviews]
            for k in ("grammar", "meaning"):
                by_arm[a][k] += int(all(v[k] for v in grades))
            passed[a] = all(v["grammar"] and v["meaning"] for v in grades)
            by_arm[a]["accepted"] += int(passed[a])
            by_arm[a]["accepted_reachable"] += int(passed[a] and choice["reachable"])
        if passed["revision"] == passed["automatic"]:
            counts["both" if passed["revision"] else "neither"] += 1
        else:
            preferred = "revision" if passed["revision"] else "automatic"
            counts[preferred + "_only"] += 1
            counts[preferred + "_only_reachable"] += int(
                family["choices"][preferred]["reachable"]
            )
    save_json(
        out,
        dict(
            cases=24,
            paired=counts,
            per_arm=by_arm,
            threshold=counts["revision_only_reachable"] >= 4
            and counts["revision_only_reachable"] > counts["automatic_only_reachable"],
            frozen=digest(PUBLIC / "frozen_reviews.json"),
            preparation=digest(PUBLIC / "preparation.json"),
        ),
    )
    print(json.dumps(read(out), indent=2))


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    opts = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    PUBLIC.mkdir(exist_ok=True)
    with single_owner(WORK / "quality.lock"):
        (prepare if opts.action == "prepare" else score)()
