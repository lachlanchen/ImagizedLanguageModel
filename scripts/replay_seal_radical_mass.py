"""Check all whole-opening masses on the first sixteen original FIT images."""

import argparse
import gzip
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from ilm.seal_gloss import canonical
from ilm.seal_radical_posterior import Eye
from ilm.seal_radical_writer import Writer
from scripts.etym.shuowen_codh_source import ARCHIVE
from scripts.verify_seal_radical_mass import Bank, SLOT, enumerate_routes, sparse_mass


ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"
FIT_SHA = "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def authenticate(model, pin):
    root = ROOT / "models" / model
    assert digest(root / "fit.json") == pin
    manifest = json.loads((root / "fit.json").read_bytes())
    for name, expected in manifest["files"].items():
        assert digest(root / name) == expected
    return root


def run(eye_pin, writer_pin):
    assert len(os.sched_getaffinity(0)) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert digest(FIT) == FIT_SHA
    with gzip.open(FIT, "rt") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == len({r["id"] for r in rows}) == 5626 and all(r["split"] == "fit" for r in rows)
    bank = Bank.from_rows(rows)
    eye = Eye.load(authenticate("seal_radical_eye", eye_pin))
    model = Writer.load(authenticate("seal_radical_writer", writer_pin))
    expected = {(r, t): n for r, counts in bank.counts.items() for t, n in counts.items()}
    assert expected == model.observed
    assert dict(model.training) == {r["id"]: r["gloss"] for r in rows}
    assert dict(model.priors) == {t: n / bank.size for t, n in bank.prior.items()}
    all_texts = set(bank.literals)
    all_texts.update(t.replace(SLOT, r) for r in bank.counts for t in bank.variable)
    assert tuple(sorted(all_texts, key=str.encode)) == model.surfaces
    assert tuple(sorted(bank.counts, key=str.encode)) == tuple(model.radicals)
    checks = []
    with ZipFile(ARCHIVE) as archive:
        for row in rows[:16]:
            source = archive.read(row["member"])
            assert sha256(source).hexdigest() == row["source"]
            assert sha256(canonical(source).tobytes()).hexdigest() == row["canonical_sha256"]
            estimated = eye.predict(source)
            weights = estimated["radicals"]
            q = np.array([weights[r] for r in model.radicals], dtype=np.float64)
            start = perf_counter()
            direct, denominator = enumerate_routes(bank, weights)
            dense_time = perf_counter() - start
            start = perf_counter()
            sparse = sparse_mass(bank, weights)
            modes = sparse.modes()
            sparse_mode_time = perf_counter() - start
            full = sparse.expanded()
            sparse_expand_time = perf_counter() - start
            assert sum(direct.values()) == denominator and sum(full.values()) == sparse.denominator
            assert direct.keys() == full.keys() and all(
                v * sparse.denominator == full[t] * denominator for t, v in direct.items())
            top = max(direct.values())
            assert modes == sorted((t for t, v in direct.items() if v == top), key=str.encode)
            start = perf_counter()
            produced = model.distribution(q)
            native_time = perf_counter() - start
            assert produced.shape == (len(model.surfaces),) and np.all(produced >= 0)
            rational = np.array([direct.get(t, 0) / denominator for t in model.surfaces])
            max_error = float(np.abs(rational - produced).max())
            all_tied = [model.surfaces[i] for i in np.flatnonzero(produced == produced.max())]
            answer = model.decode(estimated)["arms"]["radical"]
            assert answer["gloss"] == all_tied[0] and answer["probability"] == produced.max()
            active = [r for r in model.radicals if weights[r] > 0]
            checks.append(dict(id=row["id"], source_sha256=row["source"], canonical_sha256=row["canonical_sha256"],
                               q_sha256=sha256(q.astype("<f8").tobytes()).hexdigest(),
                               native_sha256=sha256(produced.astype("<f8").tobytes()).hexdigest(),
                               exact_first=modes[0], production_first=all_tied[0], exact_ties=len(modes),
                               production_ties=len(all_tied), same_ties=modes == all_tied,
                               positive_radicals=len(active), positive_texts=len(direct),
                               enumerated_routes=len(active)*len(bank.prior),
                               sparse_count_routes=sum(len(bank.counts[r]) for r in active),
                               sparse_variable_routes=len(active)*len(bank.variable),
                               sparse_touched_texts=len(sparse.correction), exact_total_one=True,
                               max_abs_error=max_error, floating_total_error=abs(fsum(produced) - 1),
                               q_total_error=abs(fsum(q) - 1), direct_seconds=dense_time,
                               sparse_with_mode_seconds=sparse_mode_time,
                               sparse_with_mode_and_expansion_seconds=sparse_expand_time,
                               production_distribution_seconds=native_time))
    paths = ("scripts/verify_seal_radical_mass.py", "scripts/replay_seal_radical_mass.py",
             "tests/test_seal_radical_mass.py", "ilm/seal_radical_posterior.py", "ilm/seal_radical_writer.py",
             "formal/ilm_theory/IlmTheory/RadicalSurface.lean", "references/seal_radical_mass_audit_protocol.md")
    return dict(eye_sha256=eye_pin, writer_sha256=writer_pin, fit_roster_sha256=FIT_SHA,
                code={p: digest(ROOT / p) for p in paths}, cpu=sorted(os.sched_getaffinity(0)),
                process_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, numpy=np.__version__,
                fit_rows=bank.size, radicals=len(bank.counts), templates=len(bank.prior),
                variable_templates=len(bank.variable), literals=len(bank.literals), observed_pairs=len(expected),
                surfaces=len(all_texts), checks=checks,
                exact_firsts_matching=sum(c["exact_first"] == c["production_first"] for c in checks),
                exact_tie_sets_matching=sum(c["same_ties"] for c in checks),
                exact_sparse_vs_enumerated=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye-sha", required=True)
    parser.add_argument("--writer-sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = run(args.eye_sha, args.writer_sha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
