"""Join preregistered routes and the measured request costs to the two original ballots."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.bind_tla_glossary_routing import OUT as ROUTING, SOURCE
from scripts.etym import tla_translation_data as data

EVIDENCE = SOURCE.parent
QWEN = EVIDENCE / "tla_glossary_translation"
ASSESS = EVIDENCE / "tla_glossary_assessment"
ROUTE_SHA = "51c22591e44dcbc8374eaa02349f8fb39516adc355511b10959ad1041936a356"
ARMS = ("context", "focal", "exchanged", "none")
ROLES = ("primary", "secondary")


def load(path, expected):
    if data.file_hash(path) != expected:
        raise ValueError(f"Changed {path.name}")
    return json.loads(path.read_bytes())


def paired(rows, role, control):
    values = Counter()
    for r in rows:
        y = r["whole"][role]
        values[(y[r["choice"]], y[control])] += 1
    return dict(
        both=values[True, True],
        gains=values[True, False],
        losses=values[False, True],
        neither=values[False, False],
    )


def money(rows, arm):
    ns = Counter()
    tokens = Counter()
    missing = Counter()
    stops = Counter()
    seconds = 0
    for r in rows:
        obs = r["costs"][arm]
        stops[obs["stop"]] += 1
        if obs["seconds"] is not None:
            seconds += obs["seconds"]
        else:
            missing["seconds"] += 1
        for key, val in obs["durations"].items():
            if val is None:
                missing[key] += 1
            else:
                ns[key] += val
        for key, val in obs["token_counts"].items():
            if val is None:
                missing[key] += 1
            else:
                tokens[key] += val
    return dict(
        requests=len(rows),
        wall_seconds=seconds,
        model_seconds={k: v / 1e9 for k, v in ns.items()},
        token_counts=dict(tokens),
        missing=dict(missing),
        stops=dict(stops),
    )


def tally(rows):
    small = [r for r in rows if r["choice"] == "nearest"]
    return dict(
        n=len(rows),
        cpu_calls=len(rows),
        gpu_calls=len(rows) - len(small),
        avoided_gpu_calls=len(small),
        avoided_context_cost=money(small, "context"),
        cpu_route_seconds=sum(r["cpu_seconds"] for r in rows),
        methods={a: money(rows, a) for a in ARMS},
        whole={
            role: {
                a: sum(r["whole"][role][a] for r in rows) for a in (*ARMS, "nearest")
            }
            for role in ROLES
        },
        route={
            role: dict(
                whole=sum(r["whole"][role][r["choice"]] for r in rows),
                vs_context=paired(rows, role, "context"),
                vs_nearest=paired(rows, role, "nearest"),
            )
            for role in ROLES
        },
    )


def score(teacher_sha, grading_sha):
    routes = load(ROUTING / "plan.json", ROUTE_SHA)
    teacher = load(QWEN / "freeze.json", teacher_sha)
    grading = load(ASSESS / "result.json", grading_sha)
    for name, h in teacher["files"].items():
        if data.file_hash(QWEN / name) != h:
            raise ValueError(f"Changed writer archive {name}")
    votes_path = ASSESS / "judgments.jsonl.gz"
    if data.file_hash(votes_path) != grading["files"]["judgments.jsonl.gz"]:
        raise ValueError("Changed ballot join")
    grades = {}
    for v in data.records(votes_path):
        key = (v["reviewer"], v["id"], v["arm"])
        if key in grades:
            raise ValueError("Multiple votes on arm")
        grades[key] = v
    native_sha = routes["bindings"][
        str((SOURCE / "freeze.json").relative_to(data.ROOT))
    ]
    native = load(SOURCE / "freeze.json", native_sha)
    rows = []
    for split, prefix in (("dev", ""), ("test", "test_")):
        name = prefix + "emissions.json"
        nn = load(SOURCE / name, native["files"][name])["cases"]
        qq = load(QWEN / name, teacher["files"][name])["cases"]
        for r, n, q in zip(routes["cases"][split], nn, qq, strict=True):
            if not (
                r["id"] == q["id"] == n["id"]
                and r["source"] == q["source_png"] == n["source"]
                and r["component"] == n["component"] == q["component"]
            ):
                raise ValueError("Wrong route/source alignment")
            a = n["arms"]["nearest"]
            if (r["nearest_png"], r["training_id"]) != (a["png"], a["training_id"]):
                raise ValueError("Different native translation")
            outputs = dict(nearest=a, **q["arms"])
            if set(outputs) != {"nearest", *ARMS}:
                raise ValueError("Incomplete comparison")
            whole = {}
            for role in ROLES:
                whole[role] = {}
                for k, arm in outputs.items():
                    v = grades.pop((role, r["id"], k))
                    if (arm["png"], arm["stop"], split, r["component"]) != (
                        v["png"],
                        v["stop"],
                        v["split"],
                        v["component"],
                    ):
                        raise ValueError("Wrong returned answer or stop")
                    whole[role][k] = v["stopped_whole"]
            rows.append(
                dict(
                    split=split,
                    id=r["id"],
                    source=q["source_png"],
                    component=r["component"],
                    choice={"learned": "nearest", "qwen": "context"}[r["branch"]],
                    cpu_seconds=r["seconds"],
                    costs={
                        k: {
                            f: v[f]
                            for f in ("seconds", "stop", "durations", "token_counts")
                        }
                        for k, v in q["arms"].items()
                    },
                    whole=whole,
                )
            )
    if grades or len(rows) != 32:
        raise ValueError("Unexpected leftover votes or source count")
    plan = load(QWEN / "plan.json", teacher["files"]["plan.json"])
    manifest = plan["model"]["manifest"]
    total_bytes = sum(
        layer["size"] for layer in [manifest["config"], *manifest["layers"]]
    )
    result = dict(
        teacher_sha256=teacher_sha,
        assessment_sha256=grading_sha,
        plan_sha256=ROUTE_SHA,
        reader_state_bytes=(data.ROOT / "models/tla_contextual_reader/reader.json.gz")
        .stat()
        .st_size,
        qwen_manifest_payload_bytes=total_bytes,
        cpu_retriever_load_seconds=routes["load_seconds"],
        combined=tally(rows),
        splits={
            s: tally([r for r in rows if r["split"] == s]) for s in ("dev", "test")
        },
    )
    dest = ROUTING / "costs"
    outputs = {
        "rows.jsonl.gz": gzip.compress(
            b"".join(data.dump(r) + b"\n" for r in rows), mtime=0
        ),
        "result.json": data.dump(result) + b"\n",
    }
    if dest.exists():
        if any((dest / n).read_bytes() != b for n, b in outputs.items()):
            raise ValueError("Existing result differs")
    else:
        with TemporaryDirectory(dir=ROUTING) as temp:
            p = Path(temp) / "costs"
            p.mkdir()
            for n, b in outputs.items():
                (p / n).write_bytes(b)
            p.rename(dest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-sha256", required=True)
    parser.add_argument("--assessment-sha256", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            score(args.teacher_sha256, args.assessment_sha256)["combined"]["whole"]
        )
    )
