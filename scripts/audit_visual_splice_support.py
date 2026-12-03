"""Recount the exact two-clause surfaces each registered action space can write."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import os

from scripts.train_discourse_twins import digest, save_json, single_owner

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/clause_splice"
WORK = ROOT / "artifacts/clause_splice"


def paths(words, target, period):
    """All canonical actions. Each empty opening is represented once."""
    first, second = target
    cut = len(first) - 1
    if not (
        0 < cut < len(words)
        and first[-1] == period
        and tuple(first[:-1]) == tuple(words[:cut])
    ):
        return
    for resume in range(cut, len(words)):
        width = len(second) - (len(words) - resume)
        if not 0 <= width <= resume or tuple(second[width:]) != tuple(words[resume:]):
            continue
        if width == 0:
            yield cut, resume, 0, 0
        else:
            for begin in range(resume - width + 1):
                if tuple(words[begin : begin + width]) == tuple(second[:width]):
                    yield cut, resume, begin, begin + width


def emit(source, plan, period):
    cut, resume, begin, end = plan
    return tuple(source[:cut]) + (period,), tuple(source[begin:end]) + tuple(
        source[resume:]
    )


def exhaustive_check():
    compared = 0
    for n in range(2, 7):
        for words in product((0, 1), repeat=n):
            ref = {}
            for cut in range(1, n):
                for resume in range(cut, n):
                    choices = [(0, 0)]
                    choices.extend(
                        (b, e) for b in range(resume) for e in range(b + 1, resume + 1)
                    )
                    for begin, end in choices:
                        t = cut, resume, begin, end
                        ref.setdefault(emit(words, t, 2), set()).add(t)
            for target, expected in ref.items():
                if set(paths(words, target, 2)) != expected:
                    raise AssertionError(
                        "Exact surface inverse differs from forward enumeration"
                    )
                compared += 1
            if list(paths(words, ((0, 2), (3,)), 2)):
                raise AssertionError("Impossible word acquired a source address")
    return compared


def census(split, samples, align, period):
    counts = Counter()
    for sid, words, targets in samples(split):
        word = align(words, targets, period)
        options = list(paths(words, targets, period))
        if bool(options) != (word is not None):
            raise ValueError(
                f"Corpus alignment disagreement at {sid}: {options[:3]} / {word}"
            )
        if word is not None:
            c, r, b, e = word
            if b == e:
                b = e = 0
            if (c, r, b, e) not in options:
                raise ValueError(f"Nonreproducing alignment at {sid}")
        counted = [x for x in options if x[2] == x[3]]
        counts.update(
            events=1,
            reachable=int(bool(options)),
            empty_available=int(bool(counted)),
            requires_copy=int(bool(options) and not counted),
            multiple=int(len(options) > 1),
            addresses=len(options),
        )
    return dict(counts)


def band(period):
    from scripts.train_optical_event_arguments import band_pages
    from scripts.natural_reason_data import runs, word

    _, source_png, _, words, _, _ = next(band_pages())
    targets = tuple(
        tuple(runs(s))
        for s in (
            "The band was allowed to perform their scheduled concert .",
            "The band left for their next destination , Armenia , without hassle .",
        )
    )
    candidates = list(paths(words, targets, period))
    item = word("band")
    if (
        not candidates
        or any(b == e for _, _, b, e in candidates)
        or any(emit(words, p, period) != targets for p in candidates)
    ):
        raise AssertionError("Counterfactual band witness failed")
    return dict(
        selection="Motivating development input. This exact active target is an investigator-specified construction.",
        input_png_sha256=sha256(source_png).hexdigest(),
        plans=candidates,
        source_band_occurrences=words.count(item),
        target_band_occurrences=sum(g.count(item) for g in targets),
        source_words=len(words),
        first_words=len(targets[0]),
        second_words=len(targets[1]),
    )


def main():
    from scripts.natural_reason_data import word
    from scripts.etym.prepare_clause_splice import samples
    from ilm.visual_lm.clause_splice import align

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-split", required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    out = PUBLIC / "support.json"
    p = word(".")
    with single_owner(WORK / "support.lock"):
        if out.exists():
            raise FileExistsError(out)
        audited = exhaustive_check()
        result = dict(
            exhaustive_surfaces=audited,
            band=band(p),
            train=census("train", samples, align, p),
            held=census(args.held_split, samples, align, p),
            hashes={},
        )
        for path in [
            Path(__file__).resolve(),
            ROOT / "formal/span_list/VisualClauseSplice.lean",
            ROOT / "ilm/visual_lm/clause_splice.py",
            PUBLIC / "preparation.json",
            ROOT / "references/visual_clause_splice_protocol.md",
        ]:
            result["hashes"][str(path.relative_to(ROOT))] = digest(path)
        audit = (WORK / "lean.log").read_text()
        theorems = (
            "action_lengths", "align_iff", "earlier_resume_complete",
            "same_surface_iff", "no_copy_count",
        )
        expected = {
            f"'VisualClauseSplice.{name}' depends on axioms: [propext, Quot.sound]"
            for name in theorems
        }
        if set(audit.splitlines()) != expected:
            raise ValueError("Missing complete kernel axiom audit")
        result["kernel_audit"] = audit.splitlines()
        save_json(out, result)
        print(out.read_text())


if __name__ == "__main__":
    main()
