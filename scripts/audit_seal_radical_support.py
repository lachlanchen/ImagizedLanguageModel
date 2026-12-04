"""Reconstruct complete Xu-opening probabilities from FIT counts and frozen optical inputs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix

from scripts.etym import shuowen_seal_gloss_data as data
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss


ROOT = data.ROOT
NATIVE = ROOT / "references/evidence/seal_radical_reading"
OUT = NATIVE.with_name("seal_radical_support")
FIT = ROOT / "models/seal_radical_writer/fit.json"
FIT_SHA = "af2b4d10d64bf4df46ff68de31f169893a96286cffcdb50f45c71af30592ed0b"
OLD_NATIVE = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
OLD_QWEN = "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f"
LAWS = ("actual", "oracle", "direct", "prior")
SPLITS = {"dev": 679, "test": 707}
ARMS = {"radical", "direct", "nearest", "prior"}
require = data.require


def encoded(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def winner(counts):
    return min(counts, key=lambda text: (-counts[text], text))


class ConditionalCounts:
    """Enumerate all routes per radical, pool integer numerators, then mix their laws."""

    def __init__(self, fit):
        self.by_id = {row["id"]: row["gloss"] for row in fit}
        self.n = len(fit)
        require(self.n == len(self.by_id) > 0, "Invalid FIT IDs")
        self.openings = Counter(self.by_id.values())
        self.prior_mode = winner(self.openings)
        totals = Counter()
        counts = Counter()
        templates = Counter()
        for row in fit:
            r, gloss = row["radical"], row["gloss"]
            require(
                r and gloss.endswith("也") and "\0" not in r + gloss,
                "Invalid FIT clause",
            )
            t = gloss[:-1].replace(r, "\0") + "也" if len(r) == 1 else gloss
            totals[r] += 1
            counts[r, t] += 1
            templates[t] += 1
        self.radicals = sorted(totals)
        self.index = {r: i for i, r in enumerate(self.radicals)}
        variable = [t for t in templates if "\0" in t]
        surfaces = set(self.openings)
        surfaces.update(t.replace("\0", r) for r in totals for t in variable)
        self.texts = sorted(surfaces)
        self.address = {g: i for i, g in enumerate(self.texts)}
        self.oracle = {}
        starts = [0]
        columns = np.empty(len(totals) * len(templates), dtype=np.int32)
        probabilities = np.empty(len(columns), dtype=np.float64)
        for r in self.radicals:
            pooled = Counter()
            for t, freq in templates.items():
                pooled[t.replace("\0", r)] += self.n * counts[r, t] + 8 * freq
            denominator = self.n * (totals[r] + 8)
            require(sum(pooled.values()) == denominator, "Lost conditional probability")
            best = winner(pooled)
            self.oracle[r] = best, pooled[best] / denominator
            start = starts[-1]
            end = start + len(pooled)
            columns[start:end] = [self.address[g] for g in pooled]
            probabilities[start:end] = (
                np.fromiter(pooled.values(), dtype=float) / denominator
            )
            starts.append(end)
        rows = csr_matrix(
            (probabilities[: starts[-1]], columns[: starts[-1]], starts),
            shape=(len(totals), len(surfaces)),
        )
        self.mixture = rows.T.tocsr()
        self.novel = np.asarray([g not in self.openings for g in self.texts])
        self.novel_fraction = np.asarray(rows @ self.novel.astype(float))

    def score(self, emitted, ref):
        gold, r = ref["gloss"], ref["radical"]
        q = np.asarray(emitted["q"], dtype=np.float64)
        require(
            q.shape == (len(self.radicals),)
            and np.isfinite(q).all()
            and (q >= 0).all()
            and abs(q.sum() - 1) < 1e-8,
            "Malformed q",
        )
        p = self.mixture @ q
        norm_error = abs(float(p.sum()) - 1)
        require(norm_error < 1e-8, "Reconstructed clause law is not normalized")
        best = int(p.argmax())
        target = self.address.get(gold)
        actual_p = float(p[target]) if target is not None else 0.0
        oracle = None
        if r in self.oracle:
            mode, mode_p = self.oracle[r]
            prob = (
                float(self.mixture[target, self.index[r]])
                if target is not None
                else 0.0
            )
            oracle = decision(mode, mode_p, gold, prob)
        actual = decision(self.texts[best], float(p[best]), gold, actual_p)
        nearest = emitted["neighbors"]
        votes = Counter()
        for nb in nearest:
            w = nb["weight"]
            require(math.isfinite(w) and w >= 0, "Invalid neighbor weight")
            votes[self.by_id[nb["id"]]] += w
        arms = emitted["arms"]
        direct = None
        modal_error = None
        if nearest:
            require(
                len(nearest) == len({n["id"] for n in nearest}) == 32
                and abs(sum(votes.values()) - 1) < 1e-8,
                "Malformed neighbor law",
            )
            vote = winner(votes)
            direct = decision(vote, votes[vote], gold, votes[gold])
            frozen = arms["radical"]["gloss"]
            modal_error = actual["mode_p"] - float(p[self.address[frozen]])
            require(
                modal_error < 1e-12
                and abs(arms["radical"]["probability"] - actual["mode_p"]) < 1e-12,
                "Strict posterior mode mismatch",
            )
            require(
                vote == arms["direct"]["gloss"]
                and abs(votes[vote] - arms["direct"]["probability"]) < 1e-12
                and self.prior_mode == arms["prior"]["gloss"]
                and self.by_id[nearest[0]["id"]] == arms["nearest"]["gloss"]
                and self.radicals[int(q.argmax())] == emitted["radical_top1"],
                "Frozen decision mismatch",
            )
        else:
            require(
                all(v["stop"] == "abstain" for v in arms.values()), "Missing neighbors"
            )
        prior = decision(
            self.prior_mode,
            self.openings[self.prior_mode] / self.n,
            gold,
            self.openings[gold] / self.n,
        )
        return dict(
            fit_gloss_count=self.openings[gold],
            structural_support=target is not None,
            radical_in_fit=r in self.index,
            radical_top1=emitted["radical_top1"],
            radical_correct=r == emitted["radical_top1"],
            novel_mass=float(q @ self.novel_fraction),
            actual_mode_novel=actual["mode"] not in self.openings,
            oracle_mode_novel=None
            if oracle is None
            else oracle["mode"] not in self.openings,
            actual=actual,
            oracle=oracle,
            direct=direct,
            prior=prior,
            actual_output=arms["radical"]["gloss"],
            output_exact={
                k: v["stop"] == "complete" and v["gloss"] == gold
                for k, v in arms.items()
            },
            normalization_error=norm_error,
            released_mode_gap=modal_error,
        )


def decision(mode, mode_p, gold, gold_p):
    return dict(
        mode=mode,
        mode_p=mode_p,
        exact=mode == gold,
        gold_p=gold_p,
        bits=-math.log2(gold_p) if gold_p > 0 else None,
    )


def authenticate(pin):
    files = {"cost.json"} | {
        f"{s}.{f}" for s in SPLITS for f in ("pixels.zip", "emissions.jsonl.gz")
    }
    rec = data.verify_release(NATIVE / "freeze.json", pin, files, [FIT, data.RECEIPT])
    require(
        rec["counts"] == SPLITS and data.hash_file(FIT) == FIT_SHA,
        "Wrong FIT or cohort",
    )
    result = {}
    ids = set()
    for split, n in SPLITS.items():
        rows = data.read_jsonl(NATIVE / (split + ".emissions.jsonl.gz"))
        require(len(rows) == n, "Incomplete split")
        with ZipFile(NATIVE / (split + ".pixels.zip")) as z:
            expected = set()
            for row, src in zip(rows, data.inputs(split), strict=True):
                require(
                    row["id"] not in ids
                    and set(row["arms"]) == ARMS
                    and all(
                        src[k] == row[k] for k in ("group", "source", "id", "split")
                    ),
                    "Source mismatch",
                )
                ids.add(row["id"])
                expected.add(src["source"] + ".jpg")
                expected.update(
                    a["png"] + ".png" for a in row["arms"].values() if a["png"]
                )
            require(sorted(expected) == sorted(z.namelist()), "Image address mismatch")
            for name in expected:
                require(
                    sha256(z.read(name)).hexdigest() == name[:-4],
                    "Invalid JPEG/PNG address",
                )
        result[split] = rows
    return rec, result


def summary(rows):
    result = dict(
        n=len(rows),
        gold_seen_in_fit=sum(r["fit_gloss_count"] > 0 for r in rows),
        support=sum(r["actual"]["gold_p"] > 0 for r in rows),
        novel_supported_gold=sum(
            r["fit_gloss_count"] == 0 and r["actual"]["gold_p"] > 0 for r in rows
        ),
        unreachable_gold=sum(not r["structural_support"] for r in rows),
        missing_radical=sum(not r["radical_in_fit"] for r in rows),
        radical_top1=sum(r["radical_correct"] for r in rows),
        emitted_novel=sum(r["actual_mode_novel"] for r in rows),
        oracle_novel=sum(r["oracle_mode_novel"] is True for r in rows),
        mean_novel_probability=math.fsum(r["novel_mass"] for r in rows) / len(rows),
        frozen_exact={a: sum(r["output_exact"][a] for r in rows) for a in sorted(ARMS)},
        max_norm_error=max(r["normalization_error"] for r in rows),
        modal_string_differences=sum(
            r["actual"]["mode"] != r["actual_output"] for r in rows
        ),
        max_released_mode_gap=max(
            (
                r["released_mode_gap"]
                for r in rows
                if r["released_mode_gap"] is not None
            ),
            default=None,
        ),
    )
    result["laws"] = {}
    for k in LAWS:
        valid = [r[k] for r in rows if r[k] is not None]
        finite = [v for v in valid if v["gold_p"] > 0]
        result["laws"][k] = dict(
            available=len(valid),
            exact=sum(v["exact"] for v in valid),
            zero=len(valid) - len(finite),
            finite=len(finite),
            own_finite_mean_bits=mean(v["bits"] for v in finite),
        )
    result["common"] = {}
    for keys in [*combinations(LAWS, 2), LAWS]:
        same = [
            r
            for r in rows
            if all(r[k] is not None and r[k]["gold_p"] > 0 for k in keys)
        ]
        result["common"]["+".join(keys)] = dict(
            n=len(same), mean_bits={k: mean(r[k]["bits"] for r in same) for k in keys}
        )
    return result


def mean(values):
    vals = list(values)
    return math.fsum(vals) / len(vals) if vals else None


def main(pin):
    start = time.perf_counter()
    seal, emitted = authenticate(pin)
    bank = ConditionalCounts(list(data.train()))
    require(bank.radicals == seal["radicals"], "Different q coordinates")
    entries = {r["id"]: r for r in data.codh.xu_entries()}
    rows = []
    groups = {}
    for split in SPLITS:
        refs = data.references(
            split,
            freeze_path=data.NATIVE / "freeze.json",
            freeze_sha256=OLD_NATIVE,
            supplemental_path=NATIVE.with_name("seal_gloss_qwen") / "freeze.json",
            supplemental_sha256=OLD_QWEN,
        )
        block = []
        for ordinal, (e, r) in enumerate(zip(emitted[split], refs, strict=True)):
            original = entries[r["xu_id"]]
            require(
                r["id"] == e["id"]
                and original["char"] == r["head"]
                and original["text"] == r["text"]
                and original["radical"] == r["radical"]
                and compact_gloss(original["text"]) == r["gloss"],
                "Detached gold label",
            )
            block.append(
                {k: e[k] for k in ("id", "split", "group", "source")}
                | dict(
                    ordinal=ordinal,
                    xu_id=r["xu_id"],
                    gold_radical=r["radical"],
                    gold=r["gloss"],
                )
                | bank.score(e, r)
            )
        groups[split] = summary(block)
        rows.extend(block)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        dest = Path(tmp) / OUT.name
        dest.mkdir()
        ledger = dest / "rows.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(encoded(r) + b"\n" for r in rows), mtime=0)
        )
        result = dict(
            native_sha256=pin,
            historical_native_sha256=OLD_NATIVE,
            historical_qwen_sha256=OLD_QWEN,
            xu_sha256=data.codh.XU_SHA,
            fit_sha256=FIT_SHA,
            fit_rows=bank.n,
            fit_rows_sha256=data.hash_file(data.PUBLIC / "fit.jsonl.gz"),
            radicals=len(bank.radicals),
            fit_openings=len(bank.openings),
            possible_openings=len(bank.texts),
            generated_only_openings=int(bank.novel.sum()),
            split=groups,
            rows_sha256=data.hash_file(ledger),
            code_sha256=data.hash_file(Path(__file__)),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            seconds=time.perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        cg = Path("/sys/fs/cgroup") / Path(
            "/proc/self/cgroup"
        ).read_text().strip().split("::")[-1].lstrip("/")
        result["cgroup"] = {
            k: (cg / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
            )
        }
        (dest / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(OUT)
    print(data.hash_file(OUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    main(parser.parse_args().freeze_sha256)
