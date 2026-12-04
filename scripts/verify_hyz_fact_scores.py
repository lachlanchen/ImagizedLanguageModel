"""Rejoin scored cells to both blind passes, recount primary intervals and check specimen bytes."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein

from scripts.etym import oracle_account_data as data
from scripts.etym import schwartz_propositions as annotations

HERE = data.ROOT / "references/evidence/hyz_pictured_facts_assessment"
SOURCE = HERE.with_name("hyz_pictured_facts")


def read(path):
    return json.loads(path.read_bytes())


def verify():
    seal = read(SOURCE / "freeze.json")
    result = read(HERE / "result.json")
    assert data.hash_file(SOURCE / "freeze.json") == result["freeze_sha256"]
    for name, digest in result["files"].items():
        assert data.hash_file(HERE / name) == digest
    scored = list(data.jsonlines(HERE / "scores.jsonl.gz"))
    native = list(data.jsonlines(SOURCE / "outputs.jsonl.gz"))
    index = {r["id"]: r for r in scored}
    gold = {}
    for tier in ("exact", "expanded"):
        xs = sorted((r for r in native if r["tier"] == tier),
                    key=lambda r: sha256(("schwartz-proposition-v1|" + r["account"]).encode()).digest())
        first = read(annotations.PUBLIC / (tier + ".first.json"))
        corrections = {r["ordinal"]: r["set"] for r in read(annotations.PUBLIC / (tier + ".corrections.json"))}
        for i, (r, raw) in enumerate(zip(xs, first, strict=True), 1):
            assert i == raw["ordinal"]
            decoded = {**raw, **corrections.get(i, {})}
            gold[r["id"]] = {k: decoded.get(k) for k in annotations.QUESTIONS}
    cells = 0
    for r, s in zip(native, scored, strict=True):
        assert all(s[k] == v for k, v in r.items())
        answers = gold[r["id"]]
        assert s["gold"] == answers
        for v, methods in r["views"].items():
            for arm, codes in methods.items():
                for slot, code in codes.items():
                    hit = answers[slot] == code if answers[slot] is not None else None
                    assert s["correct"][v][arm][slot] is hit
                    support = any(gold[t][slot] == answers[slot] for t in seal["folds"][r["piece"]])
                    assert s["seen"][slot] is (support if answers[slot] is not None else None)
                    cells += 1
    by_piece = defaultdict(list)
    for r in scored:
        if r["gold"]["topic"] is not None:
            by_piece[r["piece"]].append(r)
    comparisons = 0
    for view, decision in result["topic_decision"].items():
        for control, comparison in decision["paired"].items():
            deltas = []
            for group in by_piece.values():
                z = [int(r["views"][view]["context"]["topic"] == r["gold"]["topic"])
                     - int(r["views"][view][control]["topic"] == r["gold"]["topic"]) for r in group]
                deltas.append(sum(z) / len(z))
            rng = np.random.Generator(np.random.PCG64(20261205))
            samples = rng.choice(deltas, (10000, len(deltas)), replace=True).mean(axis=1)
            np.testing.assert_allclose(np.quantile(samples, [.025, .975]), comparison["ci95"], atol=1e-14)
            assert abs(sum(deltas)/len(deltas) - comparison["delta"]) < 1e-14
            comparisons += 1
    both = []
    for group in by_piece.values():
        for a, b in combinations(group, 2):
            if a["gold"]["topic"] == b["gold"]["topic"]:
                continue
            both.append((a["id"], b["id"]))
    pairs = [p for p in data.jsonlines(HERE / "pairs.jsonl.gz") if p["slot"] == "topic"]
    assert set(both) == {tuple(p["ids"]) for p in pairs}
    for p in pairs:
        for view, methods in p["both"].items():
            for arm, hit in methods.items():
                assert hit is all(index[i]["correct"][view][arm]["topic"] for i in p["ids"])

    sign_ledger = HERE.with_name("oracle_account_reading") / "huadong.emissions.jsonl.gz"
    signatures = {r["id"]: r["views"] for r in data.jsonlines(sign_ledger)}
    witnesses = {}
    native_sources = {r["id"]: r for r in data.roster("huadong")}
    members = {}
    for view, kinds in read(HERE / "specimens.json").items():
        for kind, specimens in kinds.items():
            for r in specimens:
                rid = r["id"]
                members[r["member"]] = data.strip(native_sources[rid], view)
                train = [i for i in seal["folds"][index[rid]["piece"]] if gold[i]["topic"] is not None]
                query = signatures[rid][view]["methods"]["context"]["ids"]
                distances = [Levenshtein.normalized_distance(query, signatures[i][view]["methods"]["context"]["ids"])
                             for i in train]
                best = min(distances)
                ties = [i for i, distance in zip(train, distances) if distance == best]
                assert gold[ties[0]]["topic"] == r["predictions"]["nearest"]
                witnesses[r["member"]] = dict(reader_id=ties[0], account=index[ties[0]]["account"],
                                              answer=gold[ties[0]]["topic"], normalized_distance=best,
                                              tied_ids=ties, training_source=index[ties[0]]["sources"][view])
    with ZipFile(HERE / "specimens.zip") as z:
        assert set(z.namelist()) == set(members)
        for name, raw in members.items():
            assert z.read(name) == raw
    (HERE / "nearest_witnesses.json").write_text(json.dumps(witnesses, indent=2) + "\n")
    (HERE / "recount.json").write_text(json.dumps(dict(
        result_sha256=data.hash_file(HERE / "result.json"),
        nearest_witnesses_sha256=data.hash_file(HERE / "nearest_witnesses.json"),
        verifier_sha256=data.hash_file(data.ROOT / "scripts/verify_hyz_fact_scores.py"),
        native_rows=len(native), full_answer_comparisons=cells, bootstrap_intervals=comparisons,
        within_piece_topic_pairs=len(pairs), independently_checked_native_specimens=len(members),
    ), indent=2) + "\n")


if __name__ == "__main__":
    verify()
