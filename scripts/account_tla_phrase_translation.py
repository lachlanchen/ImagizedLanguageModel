"""Join native single-mode latency and witnessed outputs with the same-source relay grades."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import comb, isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from scripts.etym import tla_translation_data as native
from scripts.freeze_tla_phrase_translation import PANEL, PUBLIC, ROOT, SPLITS


EVIDENCE = PUBLIC.parent
ASSESS = EVIDENCE / "tla_phrase_assessment"
RELAY = EVIDENCE / "tla_phrase_relay"
OUT = EVIDENCE / "tla_phrase_accounting"
ROLES = ("primary", "secondary")


def load(path, digest):
    if native.file_hash(path) != digest:
        raise ValueError(f"Changed {path.name}")
    return json.loads(path.read_bytes())


def pair_test(gains, losses):
    n = gains + losses
    return sum(comb(n, k) for k in range(gains, n + 1)) / (2**n)


def strata(arm):
    comp = arm["composition"]
    if comp is None:
        return "intact_template"
    if not comp["emitting_edges"]:
        return "empty"
    return (
        "one_emitting_phrase"
        if comp["emitting_edges"] == 1
        else "multiple_emitting_phrases"
    )


def grade_summary(rows, role):
    whole = {a: sum(r["grades"][role][a] for r in rows) for a in ("context", "relay")}
    pairs = Counter(
        (r["grades"][role]["context"], r["grades"][role]["relay"]) for r in rows
    )
    by_path = defaultdict(Counter)
    for r in rows:
        count = by_path[r["path"]]
        count["n"] += 1
        count["whole"] += r["grades"][role]["context"]
        count["novel"] += r["novel"]
        count["novel_whole"] += r["novel"] and r["grades"][role]["context"]
    return dict(
        whole=whole,
        native_gains=pairs[True, False],
        native_losses=pairs[False, True],
        both=pairs[True, True],
        neither=pairs[False, False],
        by_path=by_path,
        sign_test_native_better=pair_test(pairs[True, False], pairs[False, True]),
    )


def summary(rows):
    observed = [r for r in rows if r["relay_online_seconds"] is not None]
    small = sum(r["native_seconds"] for r in observed)
    large = sum(r["relay_online_seconds"] for r in observed)
    ratios = [r["relay_online_seconds"] / r["native_seconds"] for r in observed]
    return dict(
        n=len(rows),
        measured=len(observed),
        native_seconds=small,
        relay_seconds=large,
        ratio_summed=large / small if small else None,
        median_paired_ratio=median(ratios) if ratios else None,
        pairs_above_tenfold=sum(r >= 10 for r in ratios),
        readers={role: grade_summary(rows, role) for role in ROLES},
    )


def join(native_sha, relay_sha, grade_sha):
    phrase = load(PUBLIC / "freeze.json", native_sha)
    relay = load(RELAY / "freeze.json", relay_sha)
    grades = load(ASSESS / "result.json", grade_sha)
    if (
        relay["bindings"].get(str((PUBLIC / "freeze.json").relative_to(ROOT)))
        != native_sha
    ):
        raise ValueError("The relay expected a different native writer")
    panel = load(PANEL, phrase["bindings"][str(PANEL.relative_to(ROOT))])["panel"]
    costs = load(RELAY / "cost.json", relay["files"]["cost.json"])
    cost_by_id = {r["id"]: r for r in costs["pairs"]}
    if len(costs["pairs"]) != 48 or len(cost_by_id) != 48:
        raise ValueError("Cost ledger needs 48 distinct sources")
    vote_file = ASSESS / "judgments.jsonl.gz"
    if native.file_hash(vote_file) != grades["files"][vote_file.name]:
        raise ValueError("Ballot join changed")
    votes = {}
    for v in native.records(vote_file):
        key = v["id"], v["reviewer"], v["arm"]
        if key in votes:
            raise ValueError("Repeated source, reviewer and arm")
        votes[key] = v
    rows = []
    coverage = {}
    for split, prefix in SPLITS.items():
        filename = prefix + "emissions.json"
        full = load(PUBLIC / filename, phrase["files"][filename])["cases"]
        qwen = load(RELAY / filename, relay["files"][filename])["cases"]
        source_by_id = {r["id"]: r for r in full}
        if len(source_by_id) != len(full) or [r["id"] for r in qwen] != panel[split]:
            raise ValueError("Repeated source or wrong relay panel")
        coverage[split] = {}
        for arm in ("context", "ink"):
            by_path = defaultdict(Counter)
            for r in full:
                answer = r["arms"][arm]
                path = by_path[strata(answer)]
                path["sources"] += 1
                path["novel"] += not answer["verbatim_train"]
                path["different_spelling_at_witness"] += bool(
                    answer["composition"]
                    and answer["composition"]["different_witness_spelling"]
                )
            coverage[split][arm] = by_path
        for q in qwen:
            id_ = q["id"]
            r = source_by_id[id_]
            cost = cost_by_id.pop(id_)
            if (r["source"], r["component"], split) != (
                q["source_png"],
                q["component"],
                cost["split"],
            ):
                raise ValueError("Misaligned cost, relay or native input")
            results = {**r["arms"], **q["arms"]}
            by_role = {role: {} for role in ROLES}
            for role in ROLES:
                for arm, result in results.items():
                    v = votes.pop((id_, role, arm))
                    if (v["png"], v["stop"], v["component"], v["split"]) != (
                        result["png"],
                        result["stop"],
                        r["component"],
                        split,
                    ):
                        raise ValueError("Graded response differs from timed response")
                    by_role[role][arm] = v["stopped_whole"]
            online = cost["warm_projection_plus_http_seconds"]
            http = cost["relay"]["http_seconds"]
            proj = cost["reader"]["seconds"]
            if online is None:
                if http is not None and proj is not None:
                    raise ValueError("Missing available paired time")
            elif not isclose(online, http + proj, abs_tol=1e-9):
                raise ValueError("Reported relay time excludes a stage")
            answer = r["arms"]["context"]
            seconds = r["timings"]["context"]["wall"]
            if seconds <= 0:
                raise ValueError("Missing native single-mode time")
            rows.append(
                dict(
                    split=split,
                    id=id_,
                    component=r["component"],
                    source=r["source"],
                    native_png=answer["png"],
                    relay_png=q["arms"]["relay"]["png"],
                    path=strata(answer),
                    novel=not answer["verbatim_train"],
                    composition=answer["composition"],
                    native_seconds=seconds,
                    native_cpu_seconds=r["timings"]["context"]["cpu"],
                    relay_online_seconds=online,
                    relay_http_seconds=http,
                    reader_seconds=proj,
                    grades=by_role,
                )
            )
    if votes or cost_by_id or len(rows) != 48:
        raise ValueError("Unjoined grades or costs")
    splits = {s: summary([r for r in rows if r["split"] == s]) for s in SPLITS}
    result = dict(
        native_sha256=native_sha,
        relay_sha256=relay_sha,
        assessment_sha256=grade_sha,
        script_sha256=native.file_hash(__file__),
        coverage=coverage,
        splits=splits,
        pooled=summary(rows),
        native_joint_deployment_load_seconds=phrase["load_seconds"],
        relay_reader_load_seconds=costs["cpu_reader"]["cold_load_seconds"],
        primary_native_gate=grades["primary_passes"],
        both_splits_superior_at_tenfold=all(
            x["measured"] == 24
            and x["ratio_summed"] >= 10
            and x["readers"]["primary"]["sign_test_native_better"] <= 0.05
            for x in splits.values()
        ),
    )
    payload = gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)
    result["rows_sha256"] = native.H(payload)
    files = {"rows.jsonl.gz": payload, "result.json": native.dump(result) + b"\n"}
    if OUT.exists():
        if any((OUT / k).read_bytes() != v for k, v in files.items()):
            raise ValueError("Existing cost result differs")
    else:
        with TemporaryDirectory(dir=OUT.parent) as d:
            stage = Path(d) / "costs"
            stage.mkdir()
            for k, v in files.items():
                (stage / k).write_bytes(v)
            stage.rename(OUT)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "relay", "assessment"):
        p.add_argument("--" + name + "-sha256", required=True)
    args = p.parse_args()
    print(
        json.dumps(
            join(args.native_sha256, args.relay_sha256, args.assessment_sha256)[
                "pooled"
            ]
        )
    )
