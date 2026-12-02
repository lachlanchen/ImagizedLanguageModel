"""From the repo root: python -m scripts.certify_pooled_clause_roles"""

from fractions import Fraction
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from math import lcm, prod
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm.visual_lm.reviewed_span_choice import ReviewedWriter, candidates


ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "references/evidence/finite_subject_writer"
WEIGHTS = ROOT / "models/finite_subject_writer/reader.npz"
CHOOSER = ROOT / "models/reviewed_span_choice/chooser.json.gz"
GRAMMAR = ROOT / "models/visual_span_grammar"
FORMAL = ROOT / "formal/span_list/PooledClauseRoles.lean"
ENV = ROOT / "formal/ilm_theory"
LAKE = ROOT / "artifacts/role_binding_v1/tools/lean-4.12.0-linux/bin/lake"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bindings():
    fit_path = TRIAL / "fit.json"
    parent_path = ROOT / "references/evidence/reviewed_span_choice/fit.json"
    fit = json.loads(fit_path.read_bytes())
    parent = json.loads(parent_path.read_bytes())
    expected = {
        fit_path: "dc2a3fa8cc166cf29f135eb79ad7b8912e5af98a15db79e8fda8b64cb84e859b",
        parent_path: "d3d36861967cfba6c11693b971d0f957699bfe815f697d756eb0fdf92637963a",
        WEIGHTS: fit["weights"],
        CHOOSER: fit["chooser"],
        ROOT / "references/finite_subject_fit_registration.md": fit["settings"],
        TRIAL / "held_sources.json": fit["roster"],
        **{TRIAL / f: fit["files"][f] for f in ("answers.zip", "emissions.json")},
        **{GRAMMAR / f: h for f, h in parent["parent"].items()},
    }
    for path, wanted in expected.items():
        if digest(path) != wanted:
            raise ValueError(f"Trial input changed: {path}")
    sources = [
        FORMAL,
        Path(__file__).resolve(),
        ENV / "lean-toolchain",
        ENV / "lake-manifest.json",
        *(
            ROOT / "ilm/visual_lm" / (name + ".py")
            for name in (
                "reviewed_span_choice",
                "span_image_writer",
                "visual_span_grammar",
                "natural_reason",
            )
        ),
    ]
    return {
        str(p.relative_to(ROOT)): h
        for p, h in (expected | {p: digest(p) for p in sources}).items()
    }


def kernel_check():
    cmd = [str(LAKE) if LAKE.exists() else "lake", "env", "lean"]

    def lean(*args):
        return subprocess.check_output(
            [*cmd, *args], cwd=ENV, text=True, stderr=subprocess.STDOUT
        ).strip()

    version = lean("--version")
    report = lean("-j1", str(FORMAL))
    expected = [
        f"'PooledClauseRoles.{name}' depends on axioms: "
        "[propext, Classical.choice, Quot.sound]"
        for name in ("posterior_identity", "posterior_perm")
    ]
    if (
        not version.startswith("Lean (version 4.12.0,")
        or report.splitlines() != expected
    ):
        raise ValueError(f"Unexpected Lean check: {version}\n{report}")
    return dict(version=version, stdout=report)


class ExactMass:
    """Integer weights proportional to q(i) e(symbol | i) for each state."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            whole = model["lexicon"].tolist()
            self.lexicon = {key: i for i, key in enumerate(whole)}
            self.suffixes = {
                key: i for i, key in enumerate(model["suffixes"].tolist(), len(whole))
            }
            self.counts = model["emissions"]
            self.flags = model["flags"].tolist()
            destinations = model["transitions"].sum(axis=0).tolist()
        classes = self.counts.shape[1]
        if classes != len(whole) + len(self.suffixes) + 1:
            raise ValueError("Inconsistent optical vocabulary")
        # q(i) ∝ 4 destinations(i) + 1, including a shared EOS probability.
        # e(k | i) = (10 n(i,k) + 1) / (10 n(i) + classes).
        den = [10 * n + classes for n in self.counts.sum(axis=1).tolist()]
        common = lcm(*den)
        self.scale = [
            (4 * n + 1) * (common // d)
            for n, d in zip(destinations[:-1], den, strict=True)
        ]

    def symbol(self, word):
        if not word or len(word) % 1024:
            raise ValueError("Incomplete native word")
        whole = self.lexicon.get(sha256(word).digest())
        if whole is not None:
            return whole
        return self.suffixes.get(
            sha256(word[-2048:]).digest(), self.counts.shape[1] - 1
        )

    @cache
    def factors(self, symbol):
        by_flag = [0, 0, 0, 0]
        for flag, scale, count in zip(
            self.flags, self.scale, self.counts[:, symbol].tolist(), strict=True
        ):
            by_flag[flag] += scale * (10 * count + 1)
        neither, subject, finite, _ = by_flag
        return sum(by_flag), neither + finite, neither + subject, neither


def identity(factors):
    total, no_subject, no_finite, neither = (
        prod(word[i] for word in factors) for i in range(4)
    )
    return Fraction(total - no_subject - no_finite + neither, total)


def compare():
    reader = ExactMass(WEIGHTS)
    writer = ReviewedWriter(CHOOSER, GRAMMAR)
    rows = json.loads((TRIAL / "emissions.json").read_bytes())
    roster = json.loads((TRIAL / "held_sources.json").read_bytes())["sources"]
    if [r["family"] for r in rows] != [r["family"] for r in roster] or len(
        {r["family"] for r in rows}
    ) != 32:
        raise ValueError("Source family roster changed")

    checked, errors = [], []
    options = 0
    with ZipFile(TRIAL / "answers.zip") as archive:
        for row in rows:
            png = archive.read(row["source"] + ".png")
            if sha256(png).hexdigest() != row["source"]:
                raise ValueError("Source PNG digest disagrees with the emissions table")
            with Image.open(BytesIO(png)) as page:
                ids, ink = writer.encode_page(page)
            plans = candidates(writer.parent.grammar, ids)
            for option, ((rule, groups), saved) in enumerate(
                zip(plans, row["candidates"], strict=True)
            ):
                if rule != saved["rule"]:
                    raise ValueError("Saved production and reconstructed rule disagree")
                options += 1
                for index, (group, p) in enumerate(
                    zip(groups, saved["pooled"], strict=True)
                ):
                    words = [ink[i] for i in group]
                    factors = [reader.factors(reader.symbol(w)) for w in words]
                    exact = identity(factors)
                    if not 0 <= exact <= 1 or exact != identity(factors[::-1]):
                        raise ArithmeticError("Invalid exact probability or reversal")
                    error = abs(exact - Fraction.from_float(p))
                    if error > Fraction(1, 10**12):
                        raise ArithmeticError(
                            f"Disagreement at {(row['family'], option, index)}"
                        )
                    errors.append(error)
                    # Length-prefix each word to bind the word cuts as well as its pixels.
                    clause_hash = sha256()
                    for word in words:
                        clause_hash.update(len(word).to_bytes(8, "big"))
                        clause_hash.update(word)
                    checked.append(
                        dict(
                            family=row["family"],
                            option=option,
                            rule=rule,
                            clause=index,
                            word_count=len(words),
                            ink_sha256=clause_hash.hexdigest(),
                            saved=p,
                            exact_rounded=float(exact),
                            abs_error=float(error),
                        )
                    )
    if (len(rows), options, len(checked)) != (32, 103, 203):
        raise ValueError("Incomplete production or clause coverage")
    worst = max(errors)
    return dict(
        families=len(rows),
        productions=options,
        clauses=len(checked),
        comparison="Exact rational formula versus the archived binary64 pooled posterior, before flooring",
        max_absolute_error=float(worst),
        exact_reversal_max=0,
        worst_cases=[row for row, e in zip(checked, errors, strict=True) if e == worst],
        index_origin=0,
        per_clause=checked,
    )


def main():
    inputs = bindings()
    result = dict(inputs_sha256=inputs, kernel=kernel_check(), trial=compare())
    payload = (json.dumps(result, indent=2) + "\n").encode()
    out = TRIAL / "pooled_identity.json"
    if out.exists():
        if out.read_bytes() != payload:
            raise ValueError("Existing certificate differs from this reconstruction")
    else:
        with TemporaryDirectory(dir=TRIAL) as directory:
            tmp = Path(directory) / out.name
            tmp.write_bytes(payload)
            os.link(tmp, out)
    print(
        f"{result['trial']['clauses']} clauses, max absolute error {result['trial']['max_absolute_error']:.17g}"
    )


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    main()
