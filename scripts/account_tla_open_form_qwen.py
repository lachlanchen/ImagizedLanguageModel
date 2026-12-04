"""Join matched candidate choices, native readings, exact edition IDs and measured costs."""

import argparse
from collections import Counter
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.etym import tla_translation_data as data
from scripts.freeze_tla_open_form_reading import ASSESS, PUBLIC
from scripts.account_tla_phrase_translation import pair_test

QWEN = PUBLIC.parent / "tla_open_form_qwen"
OUT = PUBLIC.parent / "tla_open_form_qwen_assessment"


def load(path, expected):
    if data.file_hash(path) != expected:
        raise ValueError("Wrong digest for " + str(path))
    return json.loads(path.read_bytes())


def summarize(rows):
    c = Counter()
    for r in rows:
        c["words"] += 1
        c["gold_in_shortlist"] += r["rank"] is not None
        c["aligned_gold"] += r["gold"] is not None
        c["native_exact"] += r["native_exact"]
        c["qwen_exact"] += r["qwen_exact"]
        c["qwen_only"] += r["qwen_exact"] and not r["native_exact"]
        c["native_only"] += r["native_exact"] and not r["qwen_exact"]
        c["both"] += r["native_exact"] and r["qwen_exact"]
        c["neither"] += not (r["native_exact"] or r["qwen_exact"])
        c["parsed"] += r["choice"] is not None
    timed = [
        r
        for r in rows
        if r["combined_seconds"] is not None and r["native_seconds"] is not None
    ]
    small = sum(r["native_seconds"] for r in timed)
    full = sum(r["combined_seconds"] for r in timed)
    return dict(
        counts=c,
        observed_times=len(timed),
        native_seconds=small,
        combined_seconds=full,
        summed_ratio=full / small if small else None,
        median_paired_ratio=median(
            r["combined_seconds"] / r["native_seconds"] for r in timed
        )
        if timed
        else None,
        paired_one_sided_native=pair_test(c["native_only"], c["qwen_only"]),
    )


def join(native_sha, qwen_sha, assessment_sha):
    primary = load(PUBLIC / "freeze.json", native_sha)
    supplement = load(QWEN / "freeze.json", qwen_sha)
    scores = load(ASSESS / "result.json", assessment_sha)
    if (scores["freeze_sha256"], scores["shortlist_freeze_sha256"]) != (
        native_sha,
        qwen_sha,
    ):
        raise ValueError("Different graded run")
    path = ASSESS / "scores.jsonl.gz"
    if data.file_hash(path) != scores["files"][path.name]:
        raise ValueError("Annotation join changed")
    gold = {r["id"]: r for r in data.records(path)}
    costs = load(QWEN / "cost.json", supplement["files"]["cost.json"])["cases"]
    measured = {r["id"]: r for r in costs}
    names = load(
        ASSESS / "shortlist_reservation.json",
        primary["bindings"][
            str((ASSESS / "shortlist_reservation.json").relative_to(data.ROOT))
        ],
    )["cases"]
    if data.file_hash(QWEN / "raw.zip") != supplement["files"]["raw.zip"]:
        raise ValueError("Raw Qwen responses changed")
    rows = []
    with ZipFile(QWEN / "raw.zip") as raw:
        for split in ("dev", "test"):
            qfile = split + ".emissions.json"
            cases = load(QWEN / qfile, supplement["files"][qfile])["cases"]
            nfile = split + ".emissions.jsonl.gz"
            if data.file_hash(PUBLIC / nfile) != primary["files"][nfile]:
                raise ValueError("Native output ledger changed")
            wanted = {r["id"] for r in names[split]}
            predictions = {
                w["id"]: w
                for line in data.records(PUBLIC / nfile)
                for w in line["words"]
                if w["id"] in wanted
            }
            for r, selection in zip(cases, names[split], strict=True):
                ident = r["id"]
                if any(
                    r[k] != selection[k]
                    for k in (
                        "id",
                        "line_id",
                        "component",
                        "source",
                        "focal_png",
                        "word",
                        "position",
                    )
                ):
                    raise ValueError("Changed selected occurrence")
                w = predictions.pop(ident)
                word = gold[ident]
                if (
                    not w["oov"]
                    or w["focal_png"] != r["focal_png"]
                    or word["split"] != split
                ):
                    raise ValueError("Misaligned unseen spelling")
                native = w["arms"]["backoff"]
                ranks = [v for v, p in native["marginals"]["lemma_id"]]
                choices = {it["letter"]: it["lemma_id"] for it in r["choices"]}
                if (
                    len(ranks) != 8
                    or set(choices) != set("ABCDEFGH")
                    or set(ranks) != set(choices.values())
                    or r["native_top1"] != ranks[0]
                ):
                    raise ValueError("Shortlist differs from native top eight")
                text = r["text"]
                if raw.read(r["utf8_member"]) != text.encode():
                    raise ValueError("Raw reply text changed")
                letter = r["letter"]
                if letter is not None and (
                    letter not in choices or text.strip() != letter
                ):
                    raise ValueError("Nonliteral letter choice")
                decision = choices.get(letter)
                if decision != r["predicted_lemma_id"]:
                    raise ValueError("Choice and parsed lemma differ")
                target = word["gold"]["lemma_id"]
                cost = measured.pop(ident)
                if cost["split"] != split:
                    raise ValueError("Cost is from another split")
                seconds = cost["combined"]
                if seconds is not None and not isclose(
                    seconds,
                    cost["native"] + cost["extra_projection"] + cost["http"],
                    abs_tol=1e-7,
                ):
                    raise ValueError("Combined time omits a measured stage")
                rows.append(
                    dict(
                        id=ident,
                        split=split,
                        line=r["line_id"],
                        component=r["component"],
                        source=r["source"],
                        focal_png=r["focal_png"],
                        gold=target,
                        rank=ranks.index(target) + 1 if target in ranks else None,
                        native=ranks[0],
                        choice=decision,
                        letter=letter,
                        native_exact=ranks[0] == target,
                        qwen_exact=target is not None and decision == target,
                        stop=r["stop"],
                        status=r["status"],
                        native_seconds=cost["native"],
                        combined_seconds=seconds,
                    )
                )
            if predictions:
                raise ValueError("Unjoined native predictions")
    if len(rows) != 48 or measured or len(costs) != 48:
        raise ValueError("Incomplete timed evaluation")
    first_id = costs[0]["id"]
    payload = gzip.compress(b"".join(data.dump(r) + b"\n" for r in rows), mtime=0)
    result = dict(
        native_sha256=native_sha,
        qwen_sha256=qwen_sha,
        assessment_sha256=assessment_sha,
        script_sha256=data.file_hash(__file__),
        rows_sha256=data.H(payload),
        splits={
            s: summarize([r for r in rows if r["split"] == s]) for s in ("dev", "test")
        },
        all=summarize(rows),
        first_id=first_id,
        after_first=summarize([r for r in rows if r["id"] != first_id]),
    )
    files = {"rows.jsonl.gz": payload, "result.json": data.dump(result) + b"\n"}
    if OUT.exists():
        if any((OUT / p).read_bytes() != b for p, b in files.items()):
            raise ValueError("Existing result differs")
    else:
        with TemporaryDirectory(dir=OUT.parent) as d:
            stage = Path(d) / "join"
            stage.mkdir()
            for p, b in files.items():
                (stage / p).write_bytes(b)
            stage.rename(OUT)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "qwen", "assessment"):
        p.add_argument("--" + k + "-sha256", required=True)
    a = p.parse_args()
    print(
        json.dumps(join(a.native_sha256, a.qwen_sha256, a.assessment_sha256), indent=2)
    )
