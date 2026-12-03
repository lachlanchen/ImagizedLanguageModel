"""Freeze two source-only writers on unused WikiSplit train pages, then score the frozen PNGs."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from PIL import Image
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits
from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.opening_choice import OpeningChoiceWriter
from scripts.etym import prepare_opening_choice as data
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.fit_visual_spans import Images
from scripts.read_event_arguments import ink_png
from scripts.replay_opening_choice_cli import FIT_SHA, MODEL, PUBLIC, ROOT
from scripts.train_discourse_twins import single_owner
from scripts.train_visual_clause_splice import WIKI, native_scores
from scripts.write_visual_clause_splice import source_words

OUT = ROOT / "references/evidence/opening_choice_routing"
WORK = ROOT / "artifacts/opening_choice_routing"
REG = ROOT / "references/opening_choice_routing_protocol.md"
PIN = "941c04d554804f530005b63915958c7ce3fbf9785da21eec863072c025382da6"
BOUNDARY = ROOT / "models/visual_clause_boundary"
COUNT = 1024
ARMS = ("choice", "boundary")
LIMIT = 4 << 30


def bindings():
    require(
        sha(REG) == PIN and sha(PUBLIC / "fit.json") == FIT_SHA,
        "Changed registration or fit",
    )
    fit = read(PUBLIC / "fit.json")
    files = {MODEL / "model.pkl": fit["weights"]}
    for key, h in fit["bindings"]["sha256"].items():
        if key.startswith(("ilm/visual_lm/", "models/visual_clause_boundary/")):
            files[ROOT / key] = h
    prep = data.PUBLIC / "preparation.json"
    require(
        sha(prep) == "b9d18f07af1b18d29e457a4541546f0555840aee098c399f532b0e89a6e1bbe0",
        "Changed exclusion preparation",
    )
    files[data.PUBLIC / data.LOC] = read(prep)["locators_sha256"]
    for path, h in files.items():
        require(sha(path) == h, f"Changed frozen file: {path.name}")
    return dict(
        protocol_sha256=PIN,
        release_fit_sha256=FIT_SHA,
        exclusion_preparation_sha256=sha(prep),
        script_sha256=sha(Path(__file__)),
        files={str(p.relative_to(ROOT)): h for p, h in files.items()},
    )


def select_sources():
    old = data.old
    data.checked_dependencies()
    inks, norms = data.historical()
    fresh = "released_opening_choice_test"
    inkset, normset = set(), set()
    for loc in data.records(data.PUBLIC / data.LOC):
        inkset.add(bytes.fromhex(loc["source_ink"]))
        normset.add(bytes.fromhex(loc["normalized_source_sha256"]))
    require(len(inkset) == len(normset) == 256, "Wrong released exclusion roster")
    inks[fresh], norms[fresh] = inkset, normset
    after_fit = max(
        r["row"] for r in data.records(old.PUBLIC / "train.locators.jsonl.gz")
    )
    after_boundary = max(r["release_row"] for r in data.records(old.COMPARATOR))
    after = max(after_fit, after_boundary)
    # Include discarded sources from the consumed prefix as well as the fit populations.
    prefix = "consumed_wikisplit_prefix"
    inks[prefix], norms[prefix] = set(), set()
    seen_ink, seen_norm = set(), set()
    reasons = Counter()
    overlaps = Counter()
    rows = []
    with old.raw_stream("train") as stream:
        for number, raw in enumerate(stream, 1):
            source, sep, _ = raw.partition(b"\t")
            require(bool(sep), "Malformed WikiSplit source column")
            text = source.decode()
            norm = data.normalized(text)
            valid = 4 <= len(text.split()) <= 80
            if number <= after:
                norms[prefix].add(norm)
                if valid:
                    try:
                        inks[prefix].add(old.text_ink(text))
                    except old.Unrenderable:
                        pass
                continue
            reasons["examined"] += 1
            if not valid:
                reasons["source_length"] += 1
                continue
            try:
                ink = old.text_ink(text)
            except old.Unrenderable:
                reasons["unrenderable_source"] += 1
                continue
            hits = [k for k in inks if ink in inks[k] or norm in norms[k]]
            if hits:
                reasons["prior_overlap"] += 1
                overlaps.update(hits)
                continue
            if ink in seen_ink or norm in seen_norm:
                reasons["within_roster_duplicate"] += 1
                continue
            seen_ink.add(ink)
            seen_norm.add(norm)
            rows.append(
                (
                    dict(
                        id=f"wikisplit/train/{number}",
                        row=number,
                        offset=stream.tell() - len(raw),
                        length=len(raw),
                        source_text_sha256=sha256(source).hexdigest(),
                        source_ink=ink.hex(),
                        normalized_source_sha256=norm.hex(),
                    ),
                    text,
                )
            )
            reasons["admitted"] += 1
            if len(rows) == COUNT:
                break
    require(len(rows) == COUNT, "Incomplete source-only roster")
    exclusions = {
        k: dict(native=len(v), normalized=len(norms[k]), hits=overlaps[k])
        for k, v in inks.items()
    }
    return rows, dict(
        last_choice_fit_row=after_fit,
        last_boundary_fit_row=after_boundary,
        start_after=after,
        counts=reasons,
        exclusions=exclusions,
    )


def choose(plan, boundary, identical):
    q = 0.0
    if plan["action"] != "identity":
        q = (
            1.0
            if not boundary["split"]
            else (
                plan["cut_mass"]
                * plan["resume_mass"]
                * plan["opening_mass"]
                / (1 + math.log2(1 + boundary["support"]))
            )
        )
    return q, "choice" if q >= 0.15 and not identical else "boundary"


def freeze():
    start = monotonic()
    require(not OUT.exists(), "Freeze already published")
    bound = bindings()
    rows, roster = select_sources()
    preparation = monotonic() - start
    model = OpeningChoiceWriter.load(MODEL / "model.pkl")
    boundary = ClauseBoundaryWriter(BOUNDARY, "learned")
    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td) / "freeze"
        stage.mkdir()
        with ZipFile(stage / "answers.zip", "x") as z, packed(
            stage / "predictions.jsonl.gz"
        ) as ledger:
            z.comment = WIKI.encode()
            images = Images(z)
            for loc, text in rows:
                words = tuple(data.old.render(t) for t in text.split())
                p = picture(words)
                src = images.add(p)
                with Image.open(BytesIO(z.read(src + ".png"))) as page:
                    native = source_words(page)
                    require(native == words, "Source PNG changed")
                    plan = model.plan(native)
                    choice_groups = model.write(native)
                    boundary_groups, decision = boundary.answer(page)
                answers = {}
                for arm, groups in zip(
                    ARMS, (choice_groups, boundary_groups), strict=True
                ):
                    h = images.add(render_answer(groups))
                    require(
                        tuple(map(tuple, groups_from_png(z.read(h + ".png"))))
                        == tuple(map(tuple, groups)),
                        "Emitted PNG differs from native groups",
                    )
                    answers[arm] = h
                q, pick = choose(
                    plan, decision, answers["choice"] == answers["boundary"]
                )
                ledger.write(
                    line(
                        dict(
                            **loc,
                            source=src,
                            images=answers,
                            choice_decision=plan,
                            boundary_decision=decision,
                            score=q,
                            pick=pick,
                        )
                    )
                )
        receipt = dict(
            bindings=bound,
            roster=roster,
            count=COUNT,
            block_size=COUNT // 2,
            row_ranges=[
                [rows[k][0]["row"], rows[k + COUNT // 2 - 1][0]["row"]]
                for k in (0, COUNT // 2)
            ],
            training_archive=data.old.pin_release("train.tsv.zip"),
            threshold=0.15,
            files={
                name: sha(stage / name)
                for name in ("answers.zip", "predictions.jsonl.gz")
            },
            preparation_seconds=preparation,
            seconds=monotonic() - start,
            frozen_ns=time_ns(),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            cpu_cores=len(os.sched_getaffinity(0)),
            native_threads=1,
            attribution=WIKI,
        )
        require(
            receipt["peak_rss_bytes"] < LIMIT and receipt["seconds"] < 900,
            "Freeze exceeded budget",
        )
        save(stage / "freeze.json", receipt)
        stage.rename(OUT)
    print(f"Frozen {2*COUNT} outputs, raw rows {receipt['row_ranges']}", flush=True)


def summarize(rows):
    valid = [r for r in rows if r["valid"]]
    metrics = {}
    for metric in ("joint", "first", "second"):
        overlap = Counter(dict(both=0, choice_only=0, boundary_only=0, neither=0))
        correct = Counter(dict.fromkeys((*ARMS, "rule"), 0))
        rule_gain = rule_loss = 0
        for r in valid:
            c, b = (r[a][metric] for a in ARMS)
            rule = r[r["pick"]][metric]
            cell = (
                ("both" if b else "choice_only")
                if c
                else ("boundary_only" if b else "neither")
            )
            overlap[cell] += 1
            correct.update(dict(choice=c, boundary=b, rule=rule))
            rule_gain += rule and not b
            rule_loss += b and not rule
        metrics[metric] = dict(
            correct=correct,
            paired=overlap,
            ceiling=len(valid) - overlap["neither"],
            best_fixed=max(correct["choice"], correct["boundary"]),
            rule_gains=rule_gain,
            rule_losses=rule_loss,
            paired_p=float(binomtest(rule_gain, rule_gain + rule_loss).pvalue)
            if rule_gain + rule_loss
            else 1.0,
        )
    discordant = [r for r in valid if r["choice"]["joint"] != r["boundary"]["joint"]]
    positives = [i for i, r in enumerate(discordant) if r["choice"]["joint"]]
    n = len(positives)
    comparisons = n * (len(discordant) - n)
    auc = None
    if comparisons:
        ranks = rankdata([r["score"] for r in discordant])
        auc = float((ranks[positives].sum() - n * (n + 1) / 2) / comparisons)
    return dict(
        pages=len(rows),
        valid=len(valid),
        identical_png=sum(r["identical_png"] for r in rows),
        chosen=Counter(r["pick"] for r in rows),
        metrics=metrics,
        auc=auc,
        positive_negative_pairs=comparisons,
    )


def score():
    start = monotonic()
    out = OUT / "result.json"
    require(not out.exists(), "Result already published")
    freeze_file = OUT / "freeze.json"
    rev = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(freeze_file)], cwd=ROOT, text=True
    ).strip()
    require(bool(rev), "Commit the source freeze before reference scoring")
    committed = subprocess.check_output(
        ["git", "show", f"{rev}:{freeze_file.relative_to(ROOT)}"], cwd=ROOT
    )
    require(
        committed == freeze_file.read_bytes(), "Freeze differs from committed bytes"
    )
    frozen = read(freeze_file)
    current = bindings()
    score_code_sha256 = current.pop("script_sha256")
    generation = frozen["bindings"].copy()
    frozen_script = generation.pop("script_sha256")
    script_path = Path(__file__).resolve().relative_to(ROOT)
    original_script = subprocess.check_output(
        ["git", "show", f"{rev}:{script_path}"], cwd=ROOT
    )
    require(
        sha256(original_script).hexdigest() == frozen_script, "Changed generation code"
    )
    require(current == generation, "Changed frozen inputs")
    for name, h in frozen["files"].items():
        require(sha(OUT / name) == h, "Changed source-only artifact")
    require(
        data.old.pin_release("train.tsv.zip") == frozen["training_archive"],
        "Changed raw training release",
    )
    records = []
    with data.old.raw_stream("train") as src, ZipFile(OUT / "answers.zip") as z:
        for pred in data.records(OUT / "predictions.jsonl.gz"):
            src.seek(pred["offset"])
            raw = src.read(pred["length"])
            s, targets = data.old.parse(raw)
            require(
                sha256(s.encode()).hexdigest() == pred["source_text_sha256"],
                "Raw source address mismatch",
            )
            record = dict(
                id=pred["id"],
                valid=False,
                pick=pred["pick"],
                score=pred["score"],
                identical_png=pred["images"]["choice"] == pred["images"]["boundary"],
            )
            if len(targets) != 2 or not all(t.split() for t in targets):
                record["excluded"] = "invalid_target_groups"
            else:
                try:
                    target = tuple(
                        tuple(data.old.render(w) for w in t.split()) for t in targets
                    )
                except data.old.Unrenderable:
                    record["excluded"] = "unrenderable_target"
                else:
                    record["valid"] = True
                    record["reference_sha256"] = sha256(
                        ink_png(render_answer(target))
                    ).hexdigest()
                    for arm, h in pred["images"].items():
                        blob = z.read(h + ".png")
                        require(
                            sha256(blob).hexdigest() == h,
                            "Frozen output checksum mismatch",
                        )
                        record[arm] = native_scores(
                            tuple(map(tuple, groups_from_png(blob))), target
                        )
            records.append(record)
    require(len(records) == COUNT, "Cannot account for whole roster")
    half = COUNT // 2
    panels = {
        k: summarize(v)
        for k, v in (
            ("all", records),
            ("first", records[:half]),
            ("second", records[half:]),
        )
    }
    positive = all(
        panels[k]["metrics"]["joint"]["rule_gains"]
        > panels[k]["metrics"]["joint"]["rule_losses"]
        for k in ("first", "second")
    )
    require(frozen["seconds"] + monotonic() - start < 900, "Diagnostic time exceeded")
    with TemporaryDirectory(dir=WORK) as td:
        file = Path(td) / "scores.jsonl.gz"
        with packed(file) as f:
            for rec in records:
                f.write(line(rec))
        receipt = dict(
            panels=panels,
            qualifies=positive
            and panels["all"]["metrics"]["joint"]["paired_p"] <= 0.05,
            frozen_commit=rev,
            score_code_sha256=score_code_sha256,
            freeze_sha256=sha(freeze_file),
            scores_sha256=sha(file),
            excluded=Counter(r["excluded"] for r in records if not r["valid"]),
            seconds=monotonic() - start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            cpu_cores=len(os.sched_getaffinity(0)),
        )
        require(receipt["peak_rss_bytes"] < LIMIT, "Scoring RSS exceeded")
        save(Path(td) / out.name, receipt)
        file.replace(OUT / file.name)
        (Path(td) / out.name).replace(out)
    print(panels["all"]["metrics"]["joint"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "score"))
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    signal.alarm(900)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with single_owner(WORK / "audit.lock"), threadpool_limits(
        1
    ), torch.inference_mode():
        (freeze if args.action == "freeze" else score)()


if __name__ == "__main__":
    main()
