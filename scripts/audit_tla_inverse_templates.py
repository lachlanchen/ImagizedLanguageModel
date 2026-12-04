"""Invert the frozen Egyptian substitution index on released source PNGs."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import sparse
from scripts.check_tla_analogy_trace import Recount, cells, difference
from scripts.etym import tla_translation_data as data
from ilm.visual_lm.tla_analogical_writer import Retrieval, WHITE, UNKNOWN

ROOT = data.ROOT
MODEL = ROOT / "models/tla_analogical_writer"
E = ROOT / "references/evidence"
DEST = E / "tla_inverse_templates"
REASONS = (
    "exact_source",
    "outside_source_edit_class",
    "no_independent_witness",
    "old_span_absent",
    "tied_distinct_outputs",
    "supported",
)


def windows(seq):
    """Yield fixed left/right frames and nonempty, ink-bearing changes."""
    for i in range(len(seq)):
        for j in range(i + 1, min(i + 16, len(seq)) + 1):
            span = seq[i:j]
            left, right = seq[:i], seq[j:]
            if any(x is not None for x in span) and any(
                x is not None for x in left + right
            ):
                yield left, span, right


def eligible_counts(query_cells, sources):
    # Bucket query frames first. No query × template Cartesian loop is used.
    frames = defaultdict(list)
    for q, src in enumerate(query_cells):
        for left, new, right in windows(src):
            frames[left, right].append((q, new[0], new[-1]))
    counts = Counter()
    for old_source, indices in sources.items():
        for left, old, right in windows(old_source):
            # These boundary inequalities enforce the maximal-prefix-then-
            # disjoint-suffix alignment, even if the same cell repeats.
            for q, first, last in frames.get((left, right), ()):
                if first != old[0] and last != old[-1]:
                    counts[q] += len(indices)
    return counts


def inverse(query, by_new, sources):
    result = {}
    for left, new, right in windows(query):
        for old in by_new.get(new, ()):
            trial = left + old + right
            indices = sources.get(trial)
            if indices:
                aligned = difference(trial, query)
                if (aligned.old, aligned.new, aligned.left, aligned.right) != (
                    old,
                    new,
                    left,
                    right,
                ):
                    continue
                if not aligned.eligible(None, 16):
                    raise ValueError("Invalid inverse reconstruction")
                for i in indices:
                    if i in result:
                        raise ValueError(
                            "A maximal difference must have a unique address"
                        )
                    result[i] = aligned
    return result


def resource_check():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "0::"
    )[-1].lstrip("/")
    quota, period = map(int, (cg / "cpu.max").read_text().split())
    if (
        len(os.sched_getaffinity(0)) != 1
        or quota > period
        or int((cg / "memory.max").read_text()) > 4 * 2**30
        or int((cg / "memory.swap.max").read_text()) != 0
    ):
        raise ValueError("Expected one core, at most 4 GiB and zero swap")
    return cg


def checked(path, digest):
    if data.file_hash(path) != digest:
        raise ValueError("Changed binding " + str(path))


def run():
    start = monotonic()
    cg = resource_check()
    seal = E / "tla_translation/freeze.json"
    fitfile = MODEL / "fit.json"
    pins = {
        seal: "a25bc3794fd8f5c3b805c2267706f669fe1b634693a560978b47a071ce47e9fe",
        fitfile: "0a0bafd1587dc2076e6ee7980bb81c35f3c97009ea920fed9284b518fa2d76c6",
        data.RECEIPT: "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109",
        ROOT
        / "scripts/check_tla_analogy_trace.py": "dea5ccc867c395726b077f1084a240d64f8aebd0db91f9862801ce46f45319aa",
        ROOT
        / "references/tla_all_templates_protocol.md": "1a1e5aceedf10f9e3d8d89496d2772a05d3d9bd1e47454b49bdee81ff8598f61",
    }
    for p, h in pins.items():
        checked(p, h)
    freeze = json.loads(seal.read_bytes())
    for path, h in freeze["bindings"].items():
        checked(ROOT / path, h)
    for name, h in freeze["files"].items():
        checked(seal.parent / name, h)
    fit = json.loads(fitfile.read_bytes())
    for name, h in fit["files"].items():
        checked(MODEL / name, h)
    bank_path = MODEL / "bank.json.gz"
    recount = Recount.load(bank_path)
    rows = list(recount.rows.values())
    sources = defaultdict(list)
    for i, r in enumerate(rows):
        sources[r.source].append(i)
    by_new = defaultdict(set)
    for old, new in recount.rules:
        by_new[new].add(old)
    with gzip.open(bank_path, "rb") as f:
        bank = json.load(f)
    if [r.id for r in rows] != [r[0] for r in bank["rows"]]:
        raise ValueError("Native TRAIN order mismatch")
    lookup = {k: i for i, k in enumerate(bank["native_keys"])}
    scorer = Retrieval(
        {tuple(k): i for i, k in enumerate(bank["features"])},
        np.array(bank["idf"]),
        sparse.load_npz(MODEL / "source_index.npz"),
    )
    del bank
    queries = []
    for split, prefix in (("dev", ""), ("test", "test_")):
        sealed = json.loads((seal.parent / (prefix + "emissions.json")).read_bytes())[
            "cases"
        ]
        for src, record in zip(data.inputs(split), sealed, strict=True):
            decoded = data.read(src.png)
            if decoded != src.source or (src.id, sha256(src.png).hexdigest()) != (
                record["id"],
                record["source"],
            ):
                raise ValueError("Source does not match joint release")
            queries.append(
                (
                    split,
                    src.id,
                    cells(decoded),
                    record["source"],
                    record["arms"]["nearest"]["training_id"],
                )
            )
    class_counts = eligible_counts([v[2] for v in queries], sources)
    ledger = []
    for q, (split, ident, query, source_sha, nearest_id) in enumerate(queries):
        enc = tuple(WHITE if k is None else lookup.get(k, UNKNOWN) for k in query)
        sco = scorer.scores(enc)
        order = np.argsort(-sco, kind="stable")
        nearest = (
            int(order[0])
            if sco[order[0]] > 0
            else min(
                range(len(rows)),
                key=lambda i: (abs(len(query) - len(rows[i].source)), i),
            )
        )
        if rows[nearest].id != nearest_id:
            raise ValueError("Frozen nearest template differs")
        ranks = np.empty(len(rows), np.int32)
        ranks[order] = np.arange(1, len(rows) + 1)
        hits = inverse(query, by_new, sources)
        reasons = dict.fromkeys(REASONS, 0)
        reasons["exact_source"] = len(sources.get(query, ()))
        reasons["outside_source_edit_class"] = (
            len(rows) - class_counts[q] - reasons["exact_source"]
        )
        reasons["no_independent_witness"] = class_counts[q] - len(hits)
        supported = []
        for i, d in hits.items():
            row = rows[i]
            rules, proposals = recount.proposals(row, query, d)
            if not rules:
                reasons["no_independent_witness"] += 1
            elif not proposals:
                reasons["old_span_absent"] += 1
            else:
                bestrank = max(p[0] for p in proposals)
                best = [p for p in proposals if p[0] == bestrank]
                if len({p[4] for p in best}) > 1:
                    reasons["tied_distinct_outputs"] += 1
                    continue
                (count, agreement), j, old, new, _, proof = min(
                    best, key=lambda p: (p[1], p[2], p[3])
                )
                reasons["supported"] += 1
                a, b = d.addresses
                supported.append(
                    dict(
                        training_id=row.id,
                        component=row.component,
                        rank=int(ranks[i]),
                        score=float(sco[i]),
                        source_old=a,
                        source_new=b,
                        target_old=[j, j + len(old)],
                        target_new=[j, j + len(new)],
                        old_german=old,
                        replacement=new,
                        support=count,
                        boundary_agreement=agreement,
                        witness_ids=sorted(proof),
                    )
                )
        supported.sort(key=lambda r: r["rank"])
        if sum(reasons.values()) != len(rows) or min(reasons.values()) < 0:
            raise ValueError("Incomplete disjoint decision count")
        ledger.append(
            dict(
                split=split,
                id=ident,
                source_sha256=source_sha,
                eligible_source_changes=class_counts[q],
                inverse_candidates=len(hits),
                supporting_templates=supported,
                earliest_rank=supported[0]["rank"] if supported else None,
                top32=sum(v["rank"] <= 32 for v in supported),
                reasons=reasons,
            )
        )
    summary = {}
    for split in ("dev", "test"):
        rows_ = [r for r in ledger if r["split"] == split]
        assert len(rows_) == 64
        summary[split] = dict(
            queries=len(rows_),
            query_template_pairs=len(rows_) * len(rows),
            any_supported=sum(bool(r["supporting_templates"]) for r in rows_),
            any_top32=sum(r["top32"] > 0 for r in rows_),
            inverse_candidates=sum(r["inverse_candidates"] for r in rows_),
            eligible_source_changes=sum(r["eligible_source_changes"] for r in rows_),
            reasons={k: sum(r["reasons"][k] for r in rows_) for k in REASONS},
        )
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / "queries.jsonl.gz"
    receipt = DEST / "verification.json"
    if out.exists() or receipt.exists():
        raise FileExistsError(DEST)
    with gzip.open(out, "wt") as f:
        for r in ledger:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    result = dict(
        pins={str(p.relative_to(ROOT)): h for p, h in pins.items()},
        code_sha256=data.file_hash(Path(__file__)),
        queries_sha256=data.file_hash(out),
        train_rows=len(rows),
        distinct_sources=len(sources),
        directed_source_rules=len(recount.rules),
        summary=summary,
        seconds=monotonic() - start,
        resource={
            k: (cg / k).read_text().strip()
            for k in ["memory.peak", "memory.max", "memory.swap.peak", "cpu.max"]
        },
    )
    receipt.write_bytes(json.dumps(result, indent=2, allow_nan=False).encode() + b"\n")
    print(data.file_hash(receipt), summary)


if __name__ == "__main__":
    run()
