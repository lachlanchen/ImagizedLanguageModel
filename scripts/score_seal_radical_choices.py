"""Measure paired meaning assignment on the registered source order."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ilm.seal_radical_choice import CandidateScorer, assignment
from ilm.seal_radical_writer import Writer
from scripts.assess_seal_radical_outputs import authenticate, OLD_NATIVE, OLD_QWEN
from scripts.etym import shuowen_seal_gloss_data as data
from scripts.fit_seal_radical_writer import digest, encoded


OUT = Path("references/evidence/seal_radical_choice")
NATIVE = "f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c"
ARMS = ("radical", "direct", "nearest", "prior")


def rank(row):
    return sha256(("shuowen-radical-pair-v1|" + row["split"] + "|" + row["id"]).encode()).digest()


def score_pair(left, right, group, scorer, prior):
    rows = [left, right]
    words = [r["gold"]["gloss"] for r in rows]
    arms = {}
    for name in ARMS:
        if name == "radical":
            mat = [[scorer.mass(r["q"], g) for g in words] for r in rows]
        elif name == "direct":
            mat = [[r["direct"][g] for g in words] for r in rows]
        elif name == "nearest":
            mat = [[int(r["arms"][name]["gloss"] == g) for g in words] for r in rows]
        else:
            mat = [[prior.get(g, 0.) for g in words]] * 2
        arms[name] = dict(matrix=mat, **assignment(mat))
    return dict(split=left["split"], selection=group, ids=[r["id"] for r in rows],
                sources=[r["source"] for r in rows], heads=[r["gold"]["head"] for r in rows],
                glosses=words, both_supported=all(r["supported"] for r in rows),
                same_radical=left["gold"]["radical"] == right["gold"]["radical"],
                identical=words[0] == words[1], contains_unseen=any(g not in prior for g in words), arms=arms)


def summarize(pairs):
    out = {}
    for a in ARMS:
        s = np.array([p["arms"][a]["decision"] for p in pairs])
        out[a] = dict(correct=int((s == 1).sum()), tied=int((s == 0).sum()), wrong=int((s == -1).sum()),
                      fraction=float((1 + s.mean()) / 2) if s.size else None)
        if s.size:
            rng = np.random.Generator(np.random.PCG64(20261220))
            draws = s[rng.integers(s.size, size=(10000, s.size))].mean(axis=1)
            out[a]["interval"] = np.percentile((1+draws)/2, [2.5, 97.5]).tolist()
    return out


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    seal, raw, _ = authenticate(NATIVE)
    scorer, writer = CandidateScorer.load(), Writer.load()
    if list(scorer.radicals) != seal["radicals"]:
        raise ValueError("Radical order differs")
    prior = Counter(writer.training.values())
    prior = {g: n / len(writer.training) for g, n in prior.items()}
    out, pairs, max_error = {}, [], 0.
    for split in ("dev", "test"):
        refs = data.references(split, freeze_path=data.NATIVE / "freeze.json", freeze_sha256=OLD_NATIVE,
                               supplemental_path=data.NATIVE.with_name("seal_gloss_qwen") / "freeze.json",
                               supplemental_sha256=OLD_QWEN)
        rows = [r for r in raw if r["split"] == split]
        if len({r["group"] for r in rows}) != len(rows):
            raise ValueError("Expected distinct query families")
        for row, gold in zip(rows, refs, strict=True):
            if row["id"] != gold["id"]:
                raise ValueError("Reference order mismatch")
            row["gold"] = gold
            g = gold["gloss"]
            p = scorer.mass(row["q"], g)
            full = writer.distribution(row["q"])
            expected = full[writer.index[g]] if g in writer.index else 0.
            max_error = max(max_error, abs(p-expected))
            row["supported"] = p > 0
            row["direct"] = Counter()
            for neighbor in row["neighbors"]:
                row["direct"][writer.training[neighbor["id"]]] += neighbor["weight"]
        out[split] = {}
        for mode in ("all", "support_conditioned"):
            selected = sorted((r for r in rows if mode == "all" or r["supported"]), key=rank)
            batch = [score_pair(a,b,mode,scorer,prior) for a,b in zip(selected[::2],selected[1::2])]
            pairs.extend(batch)
            strata = dict(all=batch, both_supported=[p for p in batch if p["both_supported"]],
                          same_radical=[p for p in batch if p["same_radical"]],
                          different_radicals=[p for p in batch if not p["same_radical"]],
                          includes_unseen=[p for p in batch if p["contains_unseen"]])
            out[split][mode] = dict(sources=len(selected), pairs=len(batch), identical=sum(p["identical"] for p in batch),
                                    strata={s: summarize(ps) for s, ps in strata.items()})
    if max_error > 1e-12:
        raise ValueError("Candidate and full distribution disagree")
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp) / OUT.name
        root.mkdir()
        ledger = root / "pairs.jsonl.gz"
        ledger.write_bytes(gzip.compress(b"".join(encoded(p)+b"\n" for p in pairs), mtime=0))
        receipt = dict(native=NATIVE, splits=out, complete_gold_mass_max_error=max_error,
                       pass_both=all(out[s]["all"]["strata"]["all"]["radical"]["interval"][0] > .5 for s in out),
                       files={ledger.name:digest(ledger)}, bindings={str(p):digest(p) for p in (
                           "references/seal_radical_choice_protocol.md", "ilm/seal_radical_choice.py",
                           "scripts/choose_seal_meaning.py", "scripts/score_seal_radical_choices.py")})
        (root / "result.json").write_bytes(encoded(receipt)+b"\n")
        root.rename(OUT)
    print(digest(OUT / "result.json"), {s:out[s]["all"]["strata"]["all"]["radical"] for s in out})


if __name__ == "__main__":
    main()
