"""Fit, restore and evaluate pictured argument readers with an explicit absent class."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm.visual_lm.natural_reason import picture
from scripts.read_event_arguments import (
    ROOT,
    ROLES,
    clauses,
    ink_png,
    posterior,
    role_image,
)
from scripts.train_discourse_twins import digest, save_json, single_owner

WORK = ROOT / "artifacts/optical_event_arguments"
PUBLIC = ROOT / "references/evidence/optical_event_arguments"
MODELS = ROOT / "models/optical_event_arguments"
OLD = ROOT / "references/evidence/finite_subject_writer"
SPLITS = ("EWT", "GUM", "PUD")
ARMS = ("geometry", "ink")


def read(path):
    return json.loads(path.read_bytes())


def bindings():
    files = (
        Path(__file__).resolve(),
        ROOT / "scripts/read_event_arguments.py",
        ROOT / "scripts/etym/prepare_event_arguments.py",
        ROOT / "ilm/visual_lm/event_arguments.py",
        ROOT / "ilm/visual_lm/argument_distance.py",
        ROOT / "references/optical_event_arguments_protocol.md",
        ROOT / "references/optical_event_argument_estimator.md",
        PUBLIC / "preparation.json",
    )
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def band_pages():
    from scripts.natural_reason_data import runs, word

    fit = read(OLD / "fit.json")
    for name in ("emissions.json", "answers.zip"):
        if digest(OLD / name) != fit["files"][name]:
            raise ValueError("Changed band trial archive")
    row = next(r for r in read(OLD / "emissions.json") if r["family"] == 33075)
    short = picture(runs("The band left for their next destination ."))
    marked_ink, band_ink = word("left"), word("band")
    with ZipFile(OLD / "answers.zip") as archive:
        for name, key, group, passive in (
            ("full_source", row["source"], 0, False),
            ("short_active", None, 0, False),
            ("actual_reply", row["arms"]["ordered"]["image"], 1, True),
        ):
            blob = ink_png(short) if key is None else archive.read(key + ".png")
            if key is not None and sha256(blob).hexdigest() != key:
                raise ValueError("Band image hash mismatch")
            with Image.open(BytesIO(blob)) as image:
                words = clauses(image)[group]
            if words.count(marked_ink) != 1 or words.count(band_ink) != 1:
                raise ValueError("Registered anchors are ambiguous")
            who = words.index(band_ink)
            expected = (len(words), who) if passive else (who, len(words))
            yield name, blob, group, words, words.index(marked_ink), expected


def summarize_role(p, gold, words):
    n = len(words)
    pred = int(p.argmax())
    return dict(
        pred=pred,
        gold=gold,
        rank=1 + int((p > p[gold]).sum()),
        tied=int(np.count_nonzero(p == p[gold])),
        p_gold=float(p[gold]),
        p_top=float(p[pred]),
        same_ink=(
            pred == gold or (pred < n and gold < n and words[pred] == words[gold])
        ),
    )


def count_rows(rows):
    groups = defaultdict(Counter)
    for r in rows:
        roles = r["roles"]
        names = ["all", "passive" if r["passive"] else "active"]
        if r["inherited"]:
            names.append("inherited")
        if r["passive"] and roles[1]["gold"] < r["n"]:
            names.append("passive_expressed_undergoer")
        for name in names:
            c = groups[name]
            c.update(
                events=1,
                joint=int(all(a["gold"] == a["pred"] for a in roles)),
                joint_ink=int(all(a["same_ink"] for a in roles)),
            )
            for label, a in zip(ROLES, roles, strict=True):
                base = label + ("_absent" if a["gold"] == r["n"] else "_expressed")
                c[base] += 1
                c[base + "_correct"] += int(a["gold"] == a["pred"])
    return dict(groups)


def audit_failures(rows):
    out = {}
    for i, role in enumerate(ROLES):
        wrong = [r for r in rows if r["roles"][i]["pred"] != r["roles"][i]["gold"]]
        for name, selected in (
            ("all_errors", wrong),
            ("expressed", [r for r in wrong if r["roles"][i]["gold"] < r["n"]]),
            ("absent", [r for r in wrong if r["roles"][i]["gold"] == r["n"]]),
        ):
            ranks = [r["roles"][i]["rank"] for r in selected]
            out[role + "_" + name] = dict(
                n=len(ranks),
                top3=sum(k <= 3 for k in ranks),
                median_rank=float(np.median(ranks)) if ranks else None,
                same_bitmap=sum(r["roles"][i]["same_ink"] for r in selected),
                tied_at_gold=sum(r["roles"][i]["tied"] > 1 for r in selected),
            )
    return out


def fit_arm(arm):
    from scripts.etym.prepare_event_arguments import DATA, samples
    from ilm.visual_lm.event_arguments import ArgumentReader

    out = PUBLIC / (arm + ".json")
    if out.exists():
        raise FileExistsError(out)
    prepared = read(PUBLIC / "preparation.json")
    for split in ("train", *SPLITS):
        if digest(DATA / (split + ".zip")) != prepared["archives_sha256"][split]:
            raise ValueError(f"Prepared native corpus changed for {split}")
    bound = bindings()
    start = monotonic()
    observed = Counter()

    def train_rows():
        for _, words, verb, actor, undergoer, _, _ in samples("train"):
            observed["events"] += 1
            yield words, verb, actor, undergoer

    signal.alarm(1200)
    model = ArgumentReader.fit(train_rows(), geometry=arm == "geometry")
    signal.alarm(0)
    fit_seconds = monotonic() - start
    if not observed["events"]:
        raise ValueError("Empty training stream")
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as td:
        tmp = Path(td)
        weights = tmp / (arm + ".pkl")
        model.save(weights)
        restored = ArgumentReader.load(weights)
        max_drift = 0.0

        def replay(words, verb):
            nonlocal max_drift
            actual = posterior(model, words, verb)
            again = posterior(restored, words, verb)
            for p, q in zip(actual, again, strict=True):
                max_drift = max(max_drift, float(np.abs(p - q).max()))
                if max_drift > 1e-8 or p.argmax() != q.argmax():
                    raise ValueError("Restored argument reader changed its decision")
            return actual

        all_rows, summaries, error_ranks, band, examples = [], {}, {}, {}, {}
        archive_path = tmp / (arm + "_examples.zip")
        with ZipFile(archive_path, "x") as archive:
            for split in SPLITS:
                rows = []
                for source, words, verb, actor, patient, passive, inherited in samples(
                    split
                ):
                    p = replay(words, verb)
                    roles = [
                        summarize_role(dist, gold, words)
                        for dist, gold in zip(p, (actor, patient), strict=True)
                    ]
                    row = dict(
                        split=split,
                        source=source,
                        verb=verb,
                        n=len(words),
                        passive=bool(passive),
                        inherited=bool(inherited),
                        roles=roles,
                    )
                    rows.append(row)
                    passed = all(v["gold"] == v["pred"] for v in roles)
                    key = f"{split}/first_{'success' if passed else 'error'}"
                    if key not in examples:
                        examples[key] = dict(source=source, verb=verb)
                        archive.writestr(key + "/page.png", ink_png(picture(words)))
                        for name, a in zip(ROLES, roles, strict=True):
                            archive.writestr(
                                key + "/" + name + ".png",
                                ink_png(role_image(words, a["pred"])),
                            )
                if not rows:
                    raise ValueError(f"Empty evaluation split {split}")
                summaries[split] = count_rows(rows)
                error_ranks[split] = audit_failures(rows)
                all_rows.extend(rows)
            for name, png, group, words, verb, gold in band_pages():
                probs = replay(words, verb)
                roles = [
                    summarize_role(dist, mark, words)
                    for dist, mark in zip(probs, gold, strict=True)
                ]
                band[name] = dict(
                    clause=group,
                    predicate=verb,
                    n=len(words),
                    roles=roles,
                    distributions=[p.tolist() for p in probs],
                    input_sha256=sha256(png).hexdigest(),
                )
                archive.writestr("band/" + name + "/page.png", png)
                for key, a in zip(ROLES, roles, strict=True):
                    archive.writestr(
                        f"band/{name}/{key}.png", ink_png(role_image(words, a["pred"]))
                    )
        ledger = tmp / (arm + "_events.jsonl.gz")
        with ledger.open("xb") as raw, gzip.GzipFile(
            filename="", mode="wb", mtime=0, fileobj=raw
        ) as stream:
            for r in all_rows:
                stream.write(
                    (
                        json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                    ).encode()
                )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if rss >= 4 * 2**30 or fit_seconds > 1200:
            raise RuntimeError("Registered resource limit exceeded")
        paths = [(weights, MODELS), (ledger, PUBLIC), (archive_path, PUBLIC)]
        hashes = {p.name: digest(p) for p, _ in paths}
        for path, directory in paths:
            dest = directory / path.name
            if dest.exists() and digest(dest) != hashes[path.name]:
                raise ValueError(f"Conflicting file {dest}; original preserved")
            path.replace(dest)
        save_json(
            out,
            dict(
                arm=arm,
                training=observed,
                held=len(all_rows),
                measurements=summaries,
                error_ranks=error_ranks,
                band=band,
                examples=examples,
                input_hashes=bound,
                files=hashes,
                sklearn_version=__import__("sklearn").__version__,
                fit_seconds=fit_seconds,
                total_seconds=monotonic() - start,
                peak_rss_bytes=rss,
                max_restore_error=max_drift,
            ),
        )
        print(
            f"{arm}: {observed['events']} training events, {len(all_rows)} held, restored drift {max_drift:g}",
            flush=True,
        )


def measured_distances(readings):
    from ilm.visual_lm.argument_distance import compare_endpoints, pooled_argument

    panels = {}
    for name, _, _, words, _, gold in band_pages():
        outcome = [words[i] if i < len(words) else None for i in gold]
        dist = [pooled_argument(words, p) for p in readings[name]["distributions"]]
        panels[name] = (dist, outcome)
    distances = {}
    for a, b in (
        ("full_source", "actual_reply"),
        ("short_active", "actual_reply"),
        ("full_source", "short_active"),
    ):
        distances[a + "_vs_" + b] = {
            role: compare_endpoints(
                panels[a][0][i], panels[b][0][i], panels[a][1][i], panels[b][1][i]
            )
            for i, role in enumerate(ROLES)
        }
    return distances


def score():
    out = PUBLIC / "result.json"
    if out.exists():
        raise FileExistsError(out)
    stats, cases = {}, {}
    for arm in ARMS:
        stats[arm] = read(PUBLIC / (arm + ".json"))
        for name, checksum in stats[arm]["files"].items():
            folder = MODELS if name.endswith(".pkl") else PUBLIC
            if digest(folder / name) != checksum:
                raise ValueError("Changed trial file " + name)
        with gzip.open(PUBLIC / (arm + "_events.jsonl.gz"), "rt") as f:
            cases[arm] = [json.loads(line) for line in f]
    if stats["ink"]["input_hashes"] != stats["geometry"]["input_hashes"]:
        raise ValueError("Training and inference definitions changed between fits")
    paired = defaultdict(Counter)
    for a, b in zip(cases["geometry"], cases["ink"], strict=True):
        keys = ("split", "source", "verb", "n", "passive", "inherited")
        if tuple(a[k] for k in keys) != tuple(b[k] for k in keys) or [
            r["gold"] for r in a["roles"]
        ] != [r["gold"] for r in b["roles"]]:
            raise ValueError("Unmatched held argument cases")
        old, new = [all(r["gold"] == r["pred"] for r in x["roles"]) for x in (a, b)]
        paired[a["split"]][
            ("both" if old else "gain") if new else ("loss" if old else "neither")
        ] += 1
    total = sum(paired["PUD"].values())
    delta = (paired["PUD"]["gain"] - paired["PUD"]["loss"]) / total
    where = [r for r in cases["ink"] if r["passive"] and r["roles"][1]["gold"] < r["n"]]
    good = sum(all(v["gold"] == v["pred"] for v in r["roles"]) for r in where)
    ink_band = stats["ink"]["band"]
    band = {
        k: all(r["gold"] == r["pred"] for r in b["roles"]) for k, b in ink_band.items()
    }
    gates = dict(
        pud=delta >= 0.10,
        passive=bool(where) and 2 * good > len(where),
        band=all(band.values()),
    )
    save_json(
        out,
        dict(
            arms={a: digest(PUBLIC / (a + ".json")) for a in ARMS},
            joint_paired=paired,
            pud_joint_advantage=delta,
            passive_expressed=dict(correct=good, n=len(where)),
            band_correct=band,
            conditions=gates,
            extend=all(gates.values()),
            band_distances={a: measured_distances(stats[a]["band"]) for a in ARMS},
        ),
    )
    print(out.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*ARMS, "score"))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    with single_owner(WORK / "fit.lock"):
        if args.action == "score":
            score()
        else:
            fit_arm(args.action)


if __name__ == "__main__":
    main()
