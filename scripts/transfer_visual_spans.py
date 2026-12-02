"""Freeze new dictionary sources, write and mask their image replies, or join two frozen readings."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


from ilm.visual_lm.discourse_actions import WordImages
from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.reason_passage import PassageReader
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter
from scripts import confirm_standalone_etymology as prior
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.evaluate_visual_clause_split import Readback
from scripts.fit_visual_spans import ARMS, DATA, Images, ROOT, TRAIN
from scripts.natural_reason_data import QUESTION, page, runs
from scripts.train_discourse_twins import digest, save_json, single_owner

PUBLIC = ROOT / "references/evidence/span_dictionary_transfer"
PLAN = ROOT / "references/visual_span_dictionary_protocol.md"
FIT = ROOT / "references/evidence/visual_span_grammar/result.json"
WORK = ROOT / "artifacts/span_dictionary_transfer"
AXES = ("grounded", "two_sentences", "unsupported", "standalone")


def load(p):
    return json.loads(p.read_bytes())


def prepare():
    out = PUBLIC / "sources.json"
    if out.exists():
        raise FileExistsError(out)
    prior.pins()
    previous = load(prior.PUBLIC / "sources.json")["roster"]
    initial = load(prior.selector.INPUTS / "pages.json")
    excluded = list(previous) + initial
    for filename in ("training.jsonl", "holdout.json"):
        path = prior.FIT_WORK / filename
        rows = (
            load(path)
            if filename.endswith(".json")
            else [json.loads(s) for s in path.read_text().splitlines()]
        )
        excluded.extend(
            {"family": r["family"], "normalized_source_sha256": r["paragraph_sha"]}
            for r in rows
        )
    heads = {r["family"] for r in excluded}
    paragraphs = {r["normalized_source_sha256"] for r in excluded}
    rank = max(r["prior_rank"] for r in previous)
    population = prior.original_roster(load(prior.selector.RECEIPT))
    with (DATA / "train.jsonl").open() as src:
        fitted = {tuple(json.loads(next(src))["src"]) for _ in range(TRAIN)}
    index = WordImages(DATA)
    cases = []
    for r in population:
        if (
            r["prior_rank"] <= rank
            or r["family"] in heads
            or r["normalized_source_sha256"] in paragraphs
        ):
            continue
        if tuple(index.read_word(w) for w in runs(r["source"])) in fitted:
            continue
        cases.append(r)
        if len(cases) == 24:
            break
    if len(cases) != 24:
        raise ValueError("Insufficient disjoint sources")
    save_json(
        out,
        dict(
            cases=cases,
            previous_last_rank=rank,
            release=digest(prior.prior.SHARD),
            model_fit=digest(FIT),
            reader=digest(prior.READER),
            protocol=digest(PLAN),
        ),
    )
    print("Frozen dictionary sources:", len(cases), digest(out))


def emit():
    dest = PUBLIC / "emissions.json"
    if dest.exists():
        raise FileExistsError(dest)
    source = load(PUBLIC / "sources.json")
    if source["model_fit"] != digest(FIT) or source["reader"] != digest(prior.READER):
        raise ValueError("A fitted parent changed")
    fit = load(FIT)
    if any(digest(MODEL / path) != expected for path, expected in fit["model"].items()):
        raise ValueError("Frozen optical grammar changed")
    cases = source["cases"]
    writer = SpanImageWriter()
    reader = PassageReader(prior.READER)
    reader_q = picture(runs(QUESTION))
    decoder = Readback([{"text": r["head"] + " " + r["source"]} for r in cases])
    masked, ledger = [], []
    with TemporaryDirectory(dir=WORK) as temp:
        stage = Path(temp)
        with ZipFile(stage / "replies.zip", "x") as z:
            images = Images(z)
            q = images.add(reader_q)
            for r in cases:
                img = page(r)
                head, *lines = read_runs(img)
                body = sum(lines, [])
                selected, (lo, hi) = reader.answer(img, reader_q)
                if selected != body[lo : hi + 1] or not selected:
                    raise ValueError("Retrieved ink differs from its source interval")
                record = dict(
                    family=r["family"],
                    source=images.add(img),
                    selected=images.add(picture(selected)),
                    arms={},
                )
                choices = {}
                for arm in ARMS:
                    result, rule = writer.answer(picture(selected), arm)
                    image_id = images.add(result)
                    buf = BytesIO()
                    result.save(buf, format="PNG")
                    groups = read_answer(buf.getvalue())
                    response = decoder.decode(groups, r["head"] + " " + r["source"])
                    if [runs(s) for s in response] != groups:
                        raise ValueError(
                            "Transcription does not reproduce original word images"
                        )
                    key = sha256((r["family"] + image_id).encode()).hexdigest()[:18]
                    choices[key] = dict(id=key, answer=response, image=image_id)
                    record["arms"][arm] = dict(
                        id=key,
                        image=image_id,
                        rule=rule,
                        reworded=[w for g in groups for w in g] != selected,
                    )
                ledger.append(record)
                masked.extend(
                    dict(head=r["head"], source=r["source"], question=QUESTION, **v)
                    for v in choices.values()
                )
        save_json(stage / "panel.json", sorted(masked, key=lambda r: r["id"]))
        save_json(
            stage / "emissions.json",
            dict(
                roster=digest(PUBLIC / "sources.json"),
                question=q,
                panel=digest(stage / "panel.json"),
                archive=digest(stage / "replies.zip"),
                cases=ledger,
            ),
        )
        for name in ("replies.zip", "panel.json", "emissions.json"):
            (stage / name).replace(PUBLIC / name)
    print("Native replies:", len(ledger) * len(ARMS), "masked readings:", len(masked))


def score():
    dest = PUBLIC / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    emissions = load(PUBLIC / "emissions.json")
    if emissions["panel"] != digest(PUBLIC / "panel.json") or emissions[
        "archive"
    ] != digest(PUBLIC / "replies.zip"):
        raise ValueError("Emissions or review panel changed")
    ids = {r["id"] for r in load(PUBLIC / "panel.json")}
    frozen = load(PUBLIC / "frozen_reviews.json")
    reviews = []
    for name, expected in frozen.items():
        path = PUBLIC / name
        if digest(path) != expected:
            raise ValueError("Review changed after freeze")
        rows = load(path)
        if {r["id"] for r in rows} != ids or len(rows) != len(ids):
            raise ValueError("Incomplete review")
        if any(
            any(not isinstance(r[k], bool) for k in AXES) or not r["note"].strip()
            for r in rows
        ):
            raise ValueError("Malformed verdict")
        reviews.append({r["id"]: r for r in rows})
    if len(reviews) != 2:
        raise ValueError("Require both assessors")

    def vote(key, idx):
        vs = [reviews[i][key] for i in ([0, 1] if idx is None else [idx])]
        r = {k: (any if k == "unsupported" else all)(v[k] for v in vs) for k in AXES}
        r["complete"] = r["grounded"] and r["two_sentences"] and not r["unsupported"]
        return r

    summaries = {}
    for label, i in (("A", 0), ("B", 1), ("conservative", None)):
        arms = {}
        for a in ARMS:
            outcomes = []
            for case in emissions["cases"]:
                item = case["arms"][a]
                v = vote(item["id"], i)
                v.update(
                    reworded_complete=item["reworded"] and v["complete"],
                    fallback=item["rule"] is None,
                )
                outcomes.append(v)
            arms[a] = {k: sum(v[k] for v in outcomes) for k in outcomes[0]}
        summaries[label] = arms
    summary = summaries["conservative"]
    flex, quote = summary["flexible"], summary["reader"]
    save_json(
        dest,
        dict(
            assessors=summaries,
            disagreements={
                k: sum(reviews[0][key][k] != reviews[1][key][k] for key in ids)
                for k in AXES
            },
            threshold=flex["reworded_complete"] >= 6
            and flex["grounded"] >= quote["grounded"]
            and flex["unsupported"] <= quote["unsupported"],
            complete_gains=sum(
                vote(c["arms"]["flexible"]["id"], None)["complete"]
                and not vote(c["arms"]["reader"]["id"], None)["complete"]
                for c in emissions["cases"]
            ),
            complete_losses=sum(
                vote(c["arms"]["reader"]["id"], None)["complete"]
                and not vote(c["arms"]["flexible"]["id"], None)["complete"]
                for c in emissions["cases"]
            ),
            frozen_reviews=digest(PUBLIC / "frozen_reviews.json"),
            emissions=digest(PUBLIC / "emissions.json"),
            protocol=digest(PLAN),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "emit", "score"])
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "owner.lock"):
        {"prepare": prepare, "emit": emit, "score": score}[args.action]()
