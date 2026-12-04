"""Join the routing decisions fixed before translation review to both readers and observed costs."""

import argparse
from collections import Counter
import gzip
from pathlib import Path
from statistics import mean
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ilm.visual_lm.tla_analogical_writer import EgyptianWriter
from scripts.freeze_tla_translation import (
    MODEL,
    PANEL,
    PUBLIC,
    ROOT,
    SPLITS,
    data,
    read_json,
)
from scripts.score_tla_translation import pin
from scripts.translate_tla_assisted import student_decision

QWEN = ROOT / "references/evidence/tla_qwen_translation"
OUT = ROOT / "references/evidence/tla_translation_routing"


def matched_receipt(path, digest):
    if data.file_hash(path) != digest:
        raise ValueError(f"Receipt differs: {path.name}")
    return read_json(path)


def json_lines(path, digest):
    import json

    if data.file_hash(path) != digest:
        raise ValueError(f"Ledger differs: {path.name}")
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def paired(rows, comparator, reader):
    a = [r["whole"][reader] for r in rows]
    return dict(
        both=sum(x["route"] and x[comparator] for x in a),
        gains=sum(x["route"] and not x[comparator] for x in a),
        losses=sum(not x["route"] and x[comparator] for x in a),
        neither=sum(not x["route"] and not x[comparator] for x in a),
    )


def summary(rows):
    small = [r for r in rows if r["branch"] == "learned"]
    total = sum(
        r["teacher_active_s"] for r in rows if r["teacher_active_s"] is not None
    )
    saved = sum(
        r["teacher_active_s"] for r in small if r["teacher_active_s"] is not None
    )
    return dict(
        sources=len(rows),
        saved_calls=len(small),
        teacher_calls=len(rows) - len(small),
        cpu_wall_seconds_with_loaded_model=sum(r["student_seconds"] for r in rows),
        missing_teacher_durations=sum(r["teacher_active_s"] is None for r in rows),
        missing_avoided_durations=sum(r["teacher_active_s"] is None for r in small),
        recorded_teacher_active_s=total,
        avoided_teacher_active_s=saved,
        retained_teacher_active_s=total - saved,
        unicode_chrf2={
            a: mean(r["chrf2"][a] for r in rows) for a in ("route", "learned", "qwen")
        },
        whole={
            reviewer: dict(
                totals={
                    a: sum(r["whole"][reviewer][a] for r in rows)
                    for a in ("route", "learned", "qwen")
                },
                either=sum(
                    r["whole"][reviewer]["learned"] or r["whole"][reviewer]["qwen"]
                    for r in rows
                ),
                on_student_branch={
                    a: sum(r["whole"][reviewer][a] for r in small)
                    for a in ("learned", "qwen")
                },
                paired_vs_qwen=paired(rows, "qwen", reviewer),
                paired_vs_student=paired(rows, "learned", reviewer),
            )
            for reviewer in ("primary", "secondary")
        },
    )


def assess(native_sha, teacher_sha, meaning_sha, wording_sha):
    native = pin(PUBLIC, native_sha)
    teacher = pin(QWEN, teacher_sha)
    meaning = matched_receipt(PANEL / "result.json", meaning_sha)
    wording = matched_receipt(PANEL / "wording.json", wording_sha)
    if (
        meaning["exact_sha256"] != wording["primary_exact_sha256"]
        or data.file_hash(PANEL / "exact.json") != meaning["exact_sha256"]
    ):
        raise ValueError("Meaning and wording refer to different answers")
    exact = read_json(PANEL / "exact.json")
    if (exact["native_sha256"], exact["qwen_sha256"]) != (native_sha, teacher_sha):
        raise ValueError("Ballots are bound to a different pair of releases")
    votes = json_lines(PANEL / "judgments.jsonl.gz", meaning["ledger_sha256"])
    grade = {
        (r["split"], r["id"], r["arm"], r["reviewer"]): r
        for r in votes
        if r["primary_sample"]
    }
    scores = json_lines(
        PANEL / "panel_chrf2.jsonl.gz", wording["files"]["panel_chrf2.jsonl.gz"]
    )
    chrf = {(r["split"], r["id"]): r["arms"] for r in scores}
    qrows = {
        (r["split"], r["id"]): r for r in read_json(QWEN / "responses.json")["cases"]
    }
    if len(chrf) != 48 or set(qrows) != set(chrf) or len(grade) != 48 * 5 * 2:
        raise ValueError("Incomplete primary panels")
    model = EgyptianWriter.load(MODEL)
    rows = []
    splits = {}
    for split, prefix in SPLITS.items():
        cases = read_json(PUBLIC / (prefix + "emissions.json"))["cases"]
        roster = read_json(PANEL / (prefix + "reservation.json"))
        ids = {r["id"] for r in roster["panel"]}
        if len(ids) != 24 or len(cases) != 64:
            raise ValueError("Unexpected panel size")
        part = []
        with ZipFile(PUBLIC / (prefix + "pixels.zip")) as pixels:
            for r in cases:
                if r["id"] not in ids:
                    continue
                raw = pixels.read(r["source"] + ".png")
                start = perf_counter()
                result, route = student_decision(model, raw)
                elapsed = perf_counter() - start
                learned = r["arms"]["learned"]
                if (
                    route != r["route"]
                    or result["png"] != pixels.read(learned["png"] + ".png")
                    or result["training_id"] != learned["training_id"]
                ):
                    raise ValueError("Restored policy or output differs")
                key = split, r["id"]
                q = qrows[key]
                if q["source"] != data.H(raw):
                    raise ValueError("Different source image for the teacher")
                branch = route["branch"]
                whole = {}
                for role in ("primary", "secondary"):
                    whole[role] = {}
                    for arm, out in (("learned", learned), ("qwen", q)):
                        v = grade[split, r["id"], arm, role]
                        if (v["png"], v["stop"]) != (out["png"], out["stop"]):
                            raise ValueError("Vote belongs to a different response")
                        whole[role][arm] = v["stopped_whole"]
                    whole[role]["route"] = whole[role][branch]
                durations = q["durations"]
                time_fields = [
                    durations[k] for k in ("prompt_eval_duration", "eval_duration")
                ]
                if q["stop"] != "failed" and any(t is None for t in time_fields):
                    raise ValueError("Missing timing of a completed model response")
                c = {arm: chrf[key][arm]["score"] for arm in ("qwen", "learned")}
                c["route"] = c[branch]
                part.append(
                    dict(
                        id=r["id"],
                        split=split,
                        source=r["source"],
                        component=r["component"],
                        branch=branch,
                        route=route,
                        selected_png=(q if branch == "qwen" else learned)["png"],
                        whole=whole,
                        chrf2=c,
                        teacher_active_s=None
                        if None in time_fields
                        else sum(time_fields) / 1e9,
                        student_seconds=elapsed,
                    )
                )
        splits[split] = summary(part)
        splits[split]["all_64_routes"] = dict(
            Counter(r["route"]["branch"] for r in cases)
        )
        rows.extend(part)
    if {r["id"] for r in rows} != {i for _, i in qrows}:
        raise ValueError("Unjoined case")
    info = dict(
        native_sha256=native_sha,
        teacher_sha256=teacher_sha,
        meaning_sha256=meaning_sha,
        wording_sha256=wording_sha,
        code_sha256=data.file_hash(Path(__file__)),
        model_fit_sha256=native["bindings"]["models/tla_analogical_writer/fit.json"],
        model_bytes=read_json(MODEL / "fit.json")["inference_asset_bytes"],
        teacher_resident=teacher.get("resident"),
        splits=splits,
        combined=summary(rows),
    )
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as d:
        stage = Path(d) / "routing"
        stage.mkdir()
        ledger = stage / "rows.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(data.dump(r) + b"\n" for r in rows), mtime=0)
        )
        info["rows_sha256"] = data.file_hash(ledger)
        (stage / "result.json").write_bytes(data.dump(info) + b"\n")
        stage.rename(OUT)
    print(data.file_hash(OUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for tag in ("native", "teacher", "meaning", "wording"):
        parser.add_argument("--" + tag + "-sha256", required=True)
    a = parser.parse_args()
    assess(a.native_sha256, a.teacher_sha256, a.meaning_sha256, a.wording_sha256)
