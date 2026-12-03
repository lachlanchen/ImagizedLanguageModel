"""Recount paired joint role predictions and replay the public routed reader CLI."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/subject_route"
MODELS = ROOT / "models/subject_route"
SPLITS = ("EWT", "GUM")
GROUPS = ("all", "inherited")
ARMS = ("ink", "geometry")
ROLES = ("actor", "undergoer")
SEED = 20261203
DRAWS = 10000


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"File digest mismatch: {path.relative_to(ROOT)}")


@dataclass(frozen=True)
class Event:
    page: str
    inherited: bool
    direct: bool
    geometry: bool
    ink: bool


def load_events(runs, prep):
    roster = {}
    locators = PUBLIC / "locators.jsonl.gz"
    verified(locators, prep["locators_sha256"])
    with gzip.open(locators, "rb") as stream:
        for loc in map(json.loads, stream):
            split = prep["sources"][loc["file"]]["split"]
            if split in SPLITS:
                for verb in loc["predicates"]:
                    key = f"{loc['source']}#{verb + 1}"
                    if key in roster:
                        raise ValueError(f"Duplicate locator {key}")
                    roster[key] = (split, loc["ink_sha256"], verb, loc["words"])
    ledgers = {}
    for arm in ARMS:
        path = PUBLIC / f"{arm}_events.jsonl.gz"
        verified(path, runs[arm]["files"][path.name])
        with gzip.open(path, "rb") as stream:
            rows = list(map(json.loads, stream))
        if [r["source"] for r in rows] != list(roster):
            raise ValueError(f"{arm} event ledger differs from the registered roster")
        ledgers[arm] = rows

    events = {s: [] for s in SPLITS}
    for ink, geometry in zip(ledgers["ink"], ledgers["geometry"], strict=True):
        split, page, verb, n = roster[ink["source"]]
        if (ink["split"], ink["verb"], ink["n"]) != (split, verb, n):
            raise ValueError(f"Wrong page or predicate at {ink['source']}")
        for key in (
            "source",
            "split",
            "verb",
            "n",
            "gold",
            "gold_route",
            "passive",
            "inherited",
            "direct",
        ):
            if ink[key] != geometry[key]:
                raise ValueError(f"Unmatched {key} at {ink['source']}")
        gold = ink["gold"]
        for pair in (gold, ink["direct"], geometry["routed"], ink["routed"]):
            if len(pair) != 2 or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i <= n
                for i in pair
            ):
                raise ValueError(f"Invalid role indices at {ink['source']}")
        events[split].append(
            Event(
                page,
                ink["inherited"],
                ink["direct"] == gold,
                geometry["routed"] == gold,
                ink["routed"] == gold,
            )
        )
    for split, rows in events.items():
        expected = prep["source_audit"][split]
        observed = (
            len(rows),
            len({r.page for r in rows}),
            sum(not r.inherited for r in rows),
        )
        if observed != (
            expected["events"],
            expected["pages"],
            expected["not_inherited"],
        ):
            raise ValueError(
                f"Wrong event, sentence or inherited-subset coverage in {split}"
            )
    return events


def paired(rows, candidate, reference):
    counts = Counter((getattr(r, candidate), getattr(r, reference)) for r in rows)
    gain, loss = counts[True, False], counts[False, True]
    return dict(
        both=counts[True, True],
        gain=gain,
        loss=loss,
        neither=counts[False, False],
        candidate_correct=counts[True, True] + gain,
        reference_correct=counts[True, True] + loss,
        net_events=gain - loss,
        net_pp=100 * (gain - loss) / len(rows) if rows else None,
    )


def recount(events):
    output = {}
    for split, rows in {
        **events,
        "pooled": list(chain.from_iterable(events.values())),
    }.items():
        output[split] = {}
        for group in GROUPS:
            part = rows if group == "all" else [r for r in rows if r.inherited]
            output[split][group] = dict(
                events=len(part),
                sentences=len({r.page for r in part}),
                ink_vs_direct=paired(part, "ink", "direct"),
                ink_vs_geometry=paired(part, "ink", "geometry"),
                geometry_vs_direct=paired(part, "geometry", "direct"),
            )
    return output


def bootstrap(events, counts, draws=DRAWS, seed=SEED):
    # Each sampled page contributes all its predicates and both comparisons together.
    rng = np.random.Generator(np.random.PCG64(seed))
    replicates = {}
    for split in SPLITS:
        pages = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
        for r in events[split]:
            contribution = (1, int(r.ink) - int(r.direct), int(r.ink) - int(r.geometry))
            pages[r.page][0] += contribution
            if r.inherited:
                pages[r.page][1] += contribution
        matrix = np.stack(list(pages.values()))
        total = np.empty((draws, 2, 3), dtype=np.int64)
        for start in range(0, draws, 64):
            block = total[start : start + 64]
            idx = rng.integers(len(matrix), size=(len(block), len(matrix)))
            block[:] = matrix[idx].sum(axis=1)
        replicates[split] = total
    replicates["pooled"] = replicates["EWT"] + replicates["GUM"]
    for split, totals in replicates.items():
        for i, group in enumerate(GROUPS):
            denom = totals[:, i, 0]
            valid = denom > 0
            panel = counts[split][group]
            panel["valid_bootstrap_draws"] = int(valid.sum())
            for j, name in enumerate(("ink_vs_direct", "ink_vs_geometry"), start=1):
                delta = 100 * totals[valid, i, j] / denom[valid]
                panel[name]["percentile95_pp"] = (
                    np.quantile(delta, [0.025, 0.975], method="linear").tolist()
                    if len(delta)
                    else None
                )


def compare(mismatches, key, actual, expected):
    if actual != expected:
        mismatches.append(dict(field=key, recounted=actual, recorded=expected))


def compare_counts(counts, runs, result, mismatches):
    for split, panels in counts.items():
        for group, panel in panels.items():
            for arm in ARMS:
                published = runs[arm]["summaries"][split][group]
                matched = panel[arm + "_vs_direct"]
                for field, value in dict(
                    n=panel["events"],
                    direct=matched["reference_correct"],
                    routed=matched["candidate_correct"],
                    gain=matched["gain"],
                    loss=matched["loss"],
                ).items():
                    compare(
                        mismatches,
                        f"{arm}/{split}/{group}/{field}",
                        value,
                        published[field],
                    )
    pooled = counts["pooled"]
    for group, panel in pooled.items():
        for key in ("both", "gain", "loss", "neither"):
            compare(
                mismatches,
                f"pooled/{group}/geometry_vs_ink/{key}",
                panel["ink_vs_geometry"][key],
                result["geometry_vs_ink"][group].get(key, 0),
            )
    band = {
        key: row["routed"] == row["gold"] for key, row in runs["ink"]["band"].items()
    }
    compare(mismatches, "band", band, result["band"])
    inherited = pooled["inherited"]
    net = inherited["ink_vs_direct"]["net_events"]
    gates = dict(
        inherited=100 * net >= 8 * inherited["events"],
        all_events=pooled["all"]["ink_vs_direct"]["net_events"] >= 0,
        geometry=inherited["ink_vs_geometry"]["net_events"] > 0,
        band=band["full_source"] and band["actual_reply"],
    )
    compare(mismatches, "conditions", gates, result["conditions"])
    compare(mismatches, "extend", all(gates.values()), result["extend"])
    compare(
        mismatches,
        "inherited_change",
        net / inherited["events"],
        result["inherited_change"],
    )
    return gates


def replay_cli(arm, run, primary, temp, mismatches):
    path = PUBLIC / f"{arm}_examples.zip"
    verified(path, run["files"][path.name])
    weights = MODELS / (arm + ".pkl")
    verified(weights, run["files"][weights.name])
    evidence = {}
    with ZipFile(path) as archive:
        for name in ("full_source", "actual_reply"):
            expected = run["band"][name]
            prefix = "band/" + name + "/"
            page = temp / f"{arm}-{name}.png"
            page.write_bytes(archive.read(prefix + "page.png"))
            page_sha = digest(page)
            compare(
                mismatches,
                f"{arm}/{name}/input",
                page_sha,
                primary["band"][name]["input_sha256"],
            )
            target = temp / f"{arm}-{name}"
            args = [
                sys.executable,
                "-m",
                "scripts.read_routed_arguments",
                str(page),
                str(target),
                "--clause",
                str(expected["clause"]),
                "--predicate",
                str(expected["verb"]),
            ]
            if arm == "geometry":
                args += ["--router", str(weights)]
            subprocess.run(
                args, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, timeout=60
            )
            output = read(target / "reading.json")
            address = [output["clause"], output["predicate"], output["words"]]
            compare(
                mismatches,
                f"{arm}/{name}/address",
                address,
                [expected["clause"], expected["verb"], expected["n"]],
            )
            evidence[name] = dict(
                input_png_sha256=page_sha,
                clause=address[0],
                predicate=address[1],
                roles={},
            )
            for i, role in enumerate(ROLES):
                label = f"{arm}/{name}/{role}"
                actual_png = (target / (role + ".png")).read_bytes()
                stored_png = archive.read(prefix + f"routed_{role}.png")
                pred = output["roles"][role]
                index = output["words"] if pred["word"] is None else pred["word"]
                p = np.asarray(pred["probabilities"], np.float64)
                q = np.asarray(expected["distributions"][i], np.float64)
                equal = np.array_equal(p, q) and p.shape == (expected["n"] + 1,)
                drift = (
                    float(np.max(np.abs(p - q)))
                    if p.shape == q.shape and len(p)
                    else None
                )
                compare(mismatches, label + "/index", index, expected["routed"][i])
                png_hash = sha256(actual_png).hexdigest()
                compare(
                    mismatches,
                    label + "/png_sha256",
                    png_hash,
                    sha256(stored_png).hexdigest(),
                )
                if not equal:
                    mismatches.append(
                        dict(
                            field=label + "/probabilities",
                            max_absolute_difference=drift,
                        )
                    )
                evidence[name]["roles"][role] = dict(
                    index=index,
                    png_sha256=png_hash,
                    png_bytes_equal=actual_png == stored_png,
                    distributions_equal=bool(equal),
                    max_absolute_difference=drift,
                    choices=len(p),
                    distribution_le_f64_sha256=sha256(
                        p.astype("<f8").tobytes()
                    ).hexdigest(),
                )
    return evidence


def main():
    result_path = PUBLIC / "result.json"
    result = read(result_path)
    runs = {}
    for arm in ARMS:
        path = PUBLIC / f"{arm}.json"
        verified(path, result["arms"][arm])
        runs[arm] = read(path)
        for source, checksum in runs[arm]["bindings"].items():
            verified(ROOT / source, checksum)
    prep = read(PUBLIC / "preparation.json")
    events = load_events(runs, prep)
    counts = recount(events)
    bootstrap(events, counts)
    mismatches = []
    gates = compare_counts(counts, runs, result, mismatches)
    primary = read(ROOT / "references/evidence/optical_event_arguments/ink.json")
    with TemporaryDirectory() as temp:
        cli = {
            arm: replay_cli(arm, runs[arm], primary, Path(temp), mismatches)
            for arm in ARMS
        }
    report = dict(
        result_sha256=digest(result_path),
        arm_receipts_sha256=result["arms"],
        audit_sha256=digest(Path(__file__)),
        outcome="Both selected positions equal the labelled actor and undergoer. A gain is a joint success "
        "only for the first named reader in the comparison. Net change is gains minus losses.",
        bootstrap=dict(
            seed=SEED,
            generator="PCG64",
            draws=DRAWS,
            units="percentage points",
            method="Within EWT and GUM independently, sample as many pictured sentences with replacement as observed. "
            "All predicates on one page share a draw. Compute the net change in joint successes divided by "
            "the resampled event count for each panel. Pool by adding resampled stratum totals. "
            "Linear 2.5th and 97.5th percentiles omit draws with no eligible events.",
            scope="Descriptive uncertainty for this finite panel. Intervals do not enter the registered conditions.",
        ),
        counts=counts,
        recounted_conditions=gates,
        cli_module="scripts.read_routed_arguments",
        cli=cli,
        mismatches=mismatches,
        verified=not mismatches,
    )
    output = PUBLIC / "replay.json"
    with TemporaryDirectory(dir=PUBLIC) as temp:
        staged = Path(temp) / output.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if output.exists():
            if staged.read_bytes() != output.read_bytes():
                raise FileExistsError(f"Different audit already published at {output}")
        else:
            os.link(staged, output)
    print(output, "mismatches", len(mismatches))
    return int(bool(mismatches))


if __name__ == "__main__":
    signal.alarm(300)
    raise SystemExit(main())
