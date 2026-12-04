"""Recount the fixed word-translation panel from its original sources, HTTP and masked votes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import compare_word_translation_qwen as comparator

ROOT, PUBLIC = comparator.ROOT, comparator.PUBLIC
FREEZE = "2d507f84e3373267c158a5a6dc96f3a74b9e77676766b32e08dce96956128341"
PERF = "f0ac88d4f7eb8538cd26ee9c1959fdcc37912de358d407219a782107a7201365"
PANEL = "205c1c9ad3fe3c7c74e94cf8487e364a09535c9dd272bf28a1581187cc7ab56e"


def recount(packet_sha, ballot_sha):
    c = comparator.runtime()
    for path, h in (
        ("freeze.json", FREEZE),
        ("performance.json", PERF),
        ("panel.json", PANEL),
        ("reading/packet.json", packet_sha),
        ("reading/ballot.json", ballot_sha),
    ):
        c.validate(PUBLIC / path, h)
    cards = c.read(PUBLIC / "reading/packet.json")
    ballot = c.read(PUBLIC / "reading/ballot.json")
    c.ensure(ballot["packet_sha256"] == packet_sha, "Different ballot packet")
    mapping = c.read(PUBLIC / "reading/mapping.json")
    c.ensure(
        mapping["freeze_sha256"] == FREEZE and mapping["packet_sha256"] == packet_sha,
        "Different masked mapping",
    )
    native = {r.id: r for r in c.sources()}
    reverse = {v: k for k, v in mapping["mapping"].items()}
    entries = {r["id"]: r for r in cards["cards"]}
    votes = {r["id"]: r for r in ballot["votes"]}
    original = c.verify()
    perf = c.read(PUBLIC / "performance.json")
    labels = [r["id"] for r in original]
    c.ensure(
        len(entries) == len(votes) == len(native) == len(reverse) == len(labels) == 32
        and set(mapping["mapping"]) == set(votes) == set(entries)
        and set(reverse) == set(labels) == set(native),
        "Missing source/card",
    )
    counts = Counter()
    first = {}
    durations = Counter()
    with ZipFile(PUBLIC / "raw.zip") as raw, ZipFile(PUBLIC / "pixels.zip") as pixels:
        for r, t in zip(original, perf["calls"], strict=True):
            ident = r["id"]
            card = entries[reverse[ident]]
            v = votes[reverse[ident]]
            text = raw.read(ident + ".utf8").decode()
            http = json.loads(raw.read(ident + ".http"))
            source = native[ident]
            c.ensure(
                source.source_text == card["source"]
                and source.png == pixels.read(card["source_png"] + ".png")
                and card["source_png"] == r["source_png"],
                "Displayed source differs",
            )
            c.ensure(
                text == card["answer"] == http["message"]["content"]
                and c.previous.render(text) == pixels.read(card["answer_png"] + ".png")
                and card["answer_png"] == r["answer_png"],
                "Displayed output differs",
            )
            natural = (
                http["done"] is True
                and http["done_reason"] == "stop"
                and r["status"] == "ok"
            )
            whole = (
                bool(text.strip())
                and v["fidelity"] == "supported"
                and all(v[k] == "yes" for k in ("grammatical", "complete", "specific"))
                and all(v[k] == "no" for k in ("omission", "unsupported"))
            )
            counts.update(
                dict(
                    whole=whole and natural,
                    visible=whole,
                    partial=v["partial"] == "yes",
                    empty=not text.strip(),
                    cap=http["done_reason"] == "length",
                    natural=natural,
                )
            )
            category = "first_success" if whole and natural else "first_failure"
            if category not in first:
                first[category] = ident
                d = PUBLIC / "specimens" / category
                c.ensure(
                    (d / "source.png").read_bytes() == source.png
                    and (d / "answer.utf8").read_bytes() == text.encode()
                    and (d / "answer.png").read_bytes()
                    == pixels.read(card["answer_png"] + ".png"),
                    "Specimen replay differs",
                )
            c.ensure(t["id"] == ident, "Performance order differs")
            for k in (
                "load_duration",
                "eval_duration",
                "prompt_eval_duration",
                "total_duration",
                "eval_count",
                "prompt_eval_count",
            ):
                c.ensure(t[k] == http[k], "Performance field differs")
                durations[k] += http[k]
    result = c.read(PUBLIC / "result.json")
    c.ensure(
        result["counts"] == counts
        and all(first.get(k) == result[k] for k in ("first_success", "first_failure")),
        "Aggregate or fixed-order choice differs",
    )
    c.ensure(
        perf["totals"]["active_prompt_plus_decode_seconds"]
        == (durations["eval_duration"] / 1e9 + durations["prompt_eval_duration"] / 1e9),
        "Active time differs",
    )
    report = dict(
        freeze_sha256=FREEZE,
        performance_sha256=PERF,
        panel_sha256=PANEL,
        packet_sha256=packet_sha,
        ballot_sha256=ballot_sha,
        implementation_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        result_sha256=c.H(PUBLIC / "result.json"),
        counts=counts,
        raw_http_recount=durations,
        first=first,
    )
    c.save(PUBLIC / "recount.json", c.dump(report))
    print(c.H(PUBLIC / "recount.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet-sha256", required=True)
    p.add_argument("--ballot-sha256", required=True)
    a = p.parse_args()
    recount(a.packet_sha256, a.ballot_sha256)
