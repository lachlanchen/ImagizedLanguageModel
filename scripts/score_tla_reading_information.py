"""Measure the information about a published lemma supplied by nearby pictured words."""

import argparse
from collections import Counter, defaultdict
import gzip
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import numpy as np

from scripts.freeze_tla_word_reading import (
    ROOT,
    PUBLIC,
    MODES,
    data,
    digest,
    encoded,
    load,
)

OUT = ROOT / "references/evidence/tla_word_reading_information"


def lemma_probs(result):
    if result is None:
        return None
    pairs = result["marginals"]["lemma_id"]
    distribution = dict(pairs)
    if len(pairs) != len(distribution) or any(
        not math.isfinite(p) or p < 0 for p in distribution.values()
    ):
        raise ValueError("Invalid lemma probabilities")
    if distribution and not math.isclose(sum(distribution.values()), 1, abs_tol=1e-8):
        raise ValueError("Lemma marginal is not normalized")
    return distribution


def reduce_group(rows, arms, bootstrap):
    kept = [r for r in rows if all(r["bits"][a] is not None for a in arms)]
    result = dict(eligible=len(rows), finite=len(kept))
    if not kept:
        return result
    result["bits_per_word"] = {a: mean(r["bits"][a] for r in kept) for a in arms}
    if bootstrap:
        groups = defaultdict(list)
        for r in kept:
            groups[r["component"]].append(r)
        for a in arms[1:]:
            delta = [
                mean(x["bits"][a] - x["bits"]["context"] for x in groups[k])
                for k in sorted(groups)
            ]
            values = np.asarray(delta)
            rng = np.random.Generator(np.random.PCG64(20261221))
            draws = rng.choice(values, (10_000, len(values)), replace=True).mean(axis=1)
            result[a + "_minus_context"] = dict(
                equal_component=float(values.mean()),
                equal_word=mean(r["bits"][a] - r["bits"]["context"] for r in kept),
                interval=list(np.quantile(draws, [0.025, 0.975])),
                components=len(values),
            )
    return result


def score(external):
    path = PUBLIC / "freeze.json"
    if digest(path) != external:
        raise ValueError("Wrong source-only release")
    release = load(path)
    for k, h in release["bindings"].items():
        if digest(ROOT / k) != h:
            raise ValueError("Binding changed: " + k)
    rows = []
    refs = data.references(freeze_path=path, freeze_sha256=external)
    for line, ref in zip(
        data.records(PUBLIC / "emissions.jsonl.gz"), refs, strict=True
    ):
        if line["id"] != ref.id or line["source"] != ref.png_sha256:
            raise ValueError("Wrong reference line")
        for w, gold in zip(line["words"], ref.words, strict=True):
            if w["id"] != gold.id or w["form_sha256"] != gold.form_sha256:
                raise ValueError("Reference word mismatch")
            y = gold.lemma_id
            arms = {a: lemma_probs(v) for a, v in w["arms"].items()}
            alphabet = set(arms["majority"])
            if any(v is not None and set(v) != alphabet for v in arms.values()):
                raise ValueError("Focal spelling controls differ in candidate support")
            bits = {}
            for a, ps in arms.items():
                p = (ps or {}).get(y, 0)
                bits[a] = -math.log2(p) if p > 0 else None
            status = (
                "missing_label"
                if not y
                else "unknown_form"
                if not alphabet
                else "unavailable_id"
                if y not in alphabet
                else "supported"
            )
            rows.append(
                dict(
                    id=w["id"],
                    source=line["id"],
                    component=line["component"],
                    form=w["form_sha256"],
                    lemma_id=y,
                    status=status,
                    ambiguous=len(alphabet) > 1,
                    has_donor=w["donor_id"] is not None,
                    bits=bits,
                )
            )
    ambiguous = [r for r in rows if r["ambiguous"]]
    shared = [r for r in ambiguous if r["has_donor"]]
    # An absent donor is distinct from a zero marginal for an offered true label.
    zero = {
        a: sum(
            r["status"] == "supported"
            and r["bits"][a] is None
            and (a != "exchanged" or r["has_donor"])
            for r in rows
        )
        for a in (*MODES, "exchanged")
    }
    result = dict(
        freeze_sha256=external,
        code_sha256=digest(Path(__file__)),
        protocol_sha256=digest(
            ROOT / "references/tla_word_reading_release_protocol.md"
        ),
        positions=len(rows),
        status=Counter(r["status"] for r in rows),
        without_donor=sum(not r["has_donor"] for r in rows),
        zeros_on_offered_targets=zero,
        all=reduce_group(rows, MODES, False),
        ambiguous=reduce_group(ambiguous, MODES, False),
        shared=reduce_group(shared, (*MODES, "exchanged"), True),
    )
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / "information"
        stage.mkdir()
        ledger = stage / "words.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(encoded(r) + b"\n" for r in rows), mtime=0)
        )
        result["ledger_sha256"] = digest(ledger)
        (stage / "result.json").write_bytes(encoded(result) + b"\n")
        stage.rename(OUT)
    print(digest(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    score(p.parse_args().freeze_sha256)
