"""Train one optical subject router and evaluate its change to a frozen reader."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from ilm.visual_lm.event_arguments import ArgumentReader
from ilm.visual_lm.natural_reason import picture
from scripts.etym.prepare_subject_routes import DATA, PUBLIC, ROOT, samples
from scripts.read_event_arguments import DEFAULT, ROLES, ink_png, posterior, role_image
from scripts.train_discourse_twins import digest, save_json, single_owner
from scripts.train_optical_event_arguments import band_pages, read

WORK = DATA.parent
MODELS = ROOT / "models/subject_route"
ARMS = ("geometry", "ink")
SPLITS = ("EWT", "GUM")


def bindings():
    prep = read(PUBLIC / "preparation.json")
    for name, sha in prep["native_files_sha256"].items():
        if digest(DATA / name) != sha:
            raise ValueError(f"Changed native corpus {name}")
    base_receipt = ROOT / "references/evidence/optical_event_arguments/ink.json"
    base = read(base_receipt)
    if digest(DEFAULT) != base["files"]["ink.pkl"]:
        raise ValueError("Changed base reader")
    for name, sha in base["input_hashes"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed argument reader dependency {name}")
    files = [
        PUBLIC / "preparation.json",
        DEFAULT,
        base_receipt,
        ROOT / "scripts/etym/prepare_subject_routes.py",
        Path(__file__).resolve(),
        ROOT / "scripts/read_routed_arguments.py",
        ROOT / "ilm/visual_lm/subject_route.py",
        ROOT / "ilm/visual_lm/routed_event_reader.py",
        ROOT / "references/learned_governing_subject_protocol.md",
        ROOT / "references/subject_route_estimator.md",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def endpoints(distributions):
    return [int(p.argmax()) for p in distributions]


class Replay:
    def __init__(self, base, router, restored):
        self.base = base
        self.router = router
        self.restored = restored
        self.max_error = 0.0
        self.count = 0

    @lru_cache(maxsize=96)
    def direct(self, words, verb):
        return posterior(self.base, words, verb)

    def case(self, words, verb, gold, truth):
        from ilm.visual_lm.routed_event_reader import RoutedArgumentReader

        words = tuple(words)
        route = self.router.route(words, verb)
        restored = self.restored.route(words, verb)
        n = len(words)
        donor, donor_role, child_role, probs = route
        probs = np.asarray(probs, dtype=np.float64)
        again = np.asarray(restored[3], dtype=np.float64)
        if (
            route[:3] != restored[:3]
            or probs.shape != (n + 1,)
            or again.shape != probs.shape
        ):
            raise ValueError("Restored router changed its choices or output shape")
        if (
            not np.isfinite(probs).all()
            or (probs < 0).any()
            or abs(probs.sum() - 1) > 1e-6
        ):
            raise ValueError("Invalid donor distribution")
        drift = float(np.abs(probs - again).max())
        if not np.isfinite(drift) or drift > 1e-8:
            raise ValueError("Restored router changed probabilities")
        self.max_error = max(self.max_error, drift)
        self.count += 1
        choice = n if donor is None else int(donor)
        if choice != int(probs.argmax()) or choice == verb:
            raise ValueError("Route is inconsistent with registered argmax")
        raw = self.direct(words, verb)
        routed = RoutedArgumentReader.apply(lambda k: self.direct(words, k), raw, route)
        record = dict(
            n=n,
            verb=verb,
            gold=list(gold),
            direct=endpoints(raw),
            routed=endpoints(routed),
            route=[
                choice,
                None if donor_role is None else int(donor_role),
                None if child_role is None else int(child_role),
            ],
            p_selected=float(probs[choice]),
        )
        if truth is not None:
            target = truth[0]
            record.update(
                gold_route=list(truth),
                donor_rank=1 + int((probs > probs[target]).sum()),
                ties_at_gold=int(np.count_nonzero(probs == probs[target])),
                p_gold=float(probs[target]),
            )
        return record, routed


def group_counts(rows):
    groups = defaultdict(Counter)
    for r in rows:
        original = r["direct"] == r["gold"]
        routed = r["routed"] == r["gold"]
        pred, gold = r["route"], r["gold_route"]
        attempted, needed = pred[0] < r["n"], gold[0] < r["n"]
        groups_for_case = [
            "all",
            "inherited" if r["inherited"] else "noninherited",
            "positive_route" if needed else "direct_target",
        ]
        for subset in groups_for_case:
            g = groups[subset]
            g.update(
                n=1,
                direct=int(original),
                routed=int(routed),
                gain=int(routed and not original),
                loss=int(original and not routed),
                changed=int(r["direct"] != r["routed"]),
                correct_choice=int(pred[0] == gold[0]),
                correct_full_route=int(pred == gold),
                attempted=int(attempted),
                false_route=int(attempted and not needed),
                missed=int(not attempted and needed),
                wrong_donor=int(attempted and needed and pred[0] != gold[0]),
                wrong_voice=int(pred[0] == gold[0] and pred != gold),
                donor_top3=int(needed and r["donor_rank"] <= 3),
            )
    return dict(groups)


def example(archive, key, page_png, words, row):
    archive.writestr(key + "/page.png", page_png)
    for arm in ("direct", "routed"):
        for role, index in zip(ROLES, row[arm], strict=True):
            archive.writestr(
                f"{key}/{arm}_{role}.png", ink_png(role_image(words, index))
            )


def promote(path, target):
    if target.exists() and digest(target) != digest(path):
        raise FileExistsError(f"Conflicting preserved output {target}")
    path.replace(target)


def fit_arm(arm):
    from ilm.visual_lm.subject_route import SubjectRouter

    out = PUBLIC / (arm + ".json")
    if out.exists():
        raise FileExistsError(out)
    bound = bindings()
    train = Counter()

    def records():
        for _, words, verb, _, _, _, _, donor, giver, receiver in samples("train"):
            train["events"] += 1
            train["routed"] += int(donor != len(words))
            yield words, verb, donor, giver, receiver

    start = monotonic()
    signal.alarm(1200)
    try:
        router = SubjectRouter.fit(records(), geometry=arm == "geometry")
    finally:
        signal.alarm(0)
    fit_seconds = monotonic() - start
    if train["events"] != 37762 or not train["routed"]:
        raise ValueError("Training exposure mismatch")
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as temp:
        tmp = Path(temp)
        weights = tmp / (arm + ".pkl")
        router.save(weights)
        replay = Replay(
            ArgumentReader.load(DEFAULT), router, SubjectRouter.load(weights)
        )
        rows, examples, band = [], {}, {}
        archive = tmp / (arm + "_examples.zip")
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as images:
            for split in SPLITS:
                for (
                    sid,
                    words,
                    verb,
                    a,
                    u,
                    passive,
                    inherited,
                    donor,
                    giver,
                    receiver,
                ) in samples(split):
                    row, _ = replay.case(words, verb, (a, u), (donor, giver, receiver))
                    row.update(
                        source=sid,
                        split=split,
                        passive=bool(passive),
                        inherited=bool(inherited),
                    )
                    rows.append(row)
                    original, new = (
                        row["direct"] == row["gold"],
                        row["routed"] == row["gold"],
                    )
                    if original != new or row["direct"] != row["routed"]:
                        kind = (
                            ("gain" if new else "loss")
                            if original != new
                            else "changed"
                        )
                        key = f"{split}/first_{kind}"
                        if key not in examples:
                            examples[key] = row
                            example(images, key, ink_png(picture(words)), words, row)
            for name, png, group, words, verb, gold in band_pages():
                row, distributions = replay.case(words, verb, gold, None)
                row.update(
                    clause=group, distributions=[p.tolist() for p in distributions]
                )
                band[name] = row
                example(images, "band/" + name, png, words, row)

        ledger = tmp / (arm + "_events.jsonl.gz")
        with ledger.open("xb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0
        ) as stream:
            for row in rows:
                stream.write(
                    (
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    ).encode()
                )
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if peak >= 4 * 2**30 or fit_seconds >= 1200:
            raise RuntimeError("Registered resource limit exceeded")
        summaries = {
            k: group_counts([r for r in rows if r["split"] == k]) for k in SPLITS
        }
        summaries["pooled"] = group_counts(rows)
        if len(rows) != sum(
            read(PUBLIC / "preparation.json")["source_audit"][s]["events"]
            for s in SPLITS
        ):
            raise ValueError("Held exposure mismatch")
        paths = [(weights, MODELS), (archive, PUBLIC), (ledger, PUBLIC)]
        hashes = {p.name: digest(p) for p, _ in paths}
        for p, destination in paths:
            promote(p, destination / p.name)
        save_json(
            out,
            dict(
                training=train,
                summaries=summaries,
                files=hashes,
                examples=examples,
                band=band,
                replayed=replay.count,
                max_restore_error=replay.max_error,
                bindings=bound,
                fit_seconds=fit_seconds,
                wall_seconds=monotonic() - start,
                peak_rss_bytes=peak,
                sklearn_version=__import__("sklearn").__version__,
            ),
        )
        print(arm, summaries["pooled"]["all"], flush=True)


def score():
    out = PUBLIC / "result.json"
    if out.exists():
        raise FileExistsError(out)
    runs = [read(PUBLIC / (a + ".json")) for a in ARMS]
    paired = defaultdict(Counter)
    ledgers = []
    for arm, run in zip(ARMS, runs, strict=True):
        for name, checksum in run["files"].items():
            folder = MODELS if name.endswith(".pkl") else PUBLIC
            if digest(folder / name) != checksum:
                raise ValueError(f"Changed output {name}")
        with gzip.open(PUBLIC / (arm + "_events.jsonl.gz")) as stream:
            ledgers.append(list(map(json.loads, stream)))
    if runs[0]["bindings"] != runs[1]["bindings"]:
        raise ValueError("Source definitions changed between arms")
    for geo, ink in zip(*ledgers, strict=True):
        for k in (
            "source",
            "split",
            "n",
            "verb",
            "gold",
            "direct",
            "inherited",
            "passive",
            "gold_route",
        ):
            if geo[k] != ink[k]:
                raise ValueError(f"Unmatched paired field {k}")
        before, after = geo["routed"] == ink["gold"], ink["routed"] == ink["gold"]
        for group in ("all", "inherited" if ink["inherited"] else "noninherited"):
            paired[group][
                ("both" if before else "gain")
                if after
                else ("loss" if before else "neither")
            ] += 1
    g, i = (x["summaries"]["pooled"] for x in runs)
    c = i["inherited"]
    band = {n: b["gold"] == b["routed"] for n, b in runs[1]["band"].items()}
    gates = dict(
        inherited=100 * (c["routed"] - c["direct"]) >= 8 * c["n"],
        all_events=i["all"]["routed"] >= i["all"]["direct"],
        band=band["full_source"] and band["actual_reply"],
        geometry=c["routed"] > g["inherited"]["routed"],
    )
    save_json(
        out,
        dict(
            arms={a: digest(PUBLIC / (a + ".json")) for a in ARMS},
            geometry_vs_ink=paired,
            conditions=gates,
            extend=all(gates.values()),
            band=band,
            inherited_change=(c["routed"] - c["direct"]) / c["n"],
        ),
    )
    print(out.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*ARMS, "score"))
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    with single_owner(WORK / "fit.lock"):
        if args.action == "score":
            score()
        else:
            fit_arm(args.action)


if __name__ == "__main__":
    main()
