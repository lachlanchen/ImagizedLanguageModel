"""Verify frozen Mandarin word-image translations, exact wording and paired dictionary choices."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import groupby
import json
import math

from scripts import assess_visual_usage as a
from scripts import reserve_visual_word_translation as reg
from scripts.reserve_visual_sentence_translation import checked
from scripts.score_visual_sentence_translation import pin

RELEASE = reg.ROOT / "references/evidence/visual_word_translation"
PUBLIC = reg.PUBLIC
ARMS = ("four_step", "one_step", "exchanged", "ordered", "genuine_free", "permuted_ink")
MODEL = reg.ROOT / "models/visual_word_run_translation"
PERM = reg.ROOT / "models/visual_word_run_translation_permuted"
FREE = ("free", "one_step", "permuted_ink")
WHITE = sha256(bytes(1024)).hexdigest()


def archive_path(cohort):
    return RELEASE / ("pixels.zip" if cohort == "external" else "kaikki_pixels.zip")


@dataclass
class Bank:
    runs: tuple
    inventory: set
    max_words: int
    max_gap: int

    @classmethod
    def read(cls, path):
        with gzip.open(path / "ink.bin.gz", "rb") as f:
            keys = []
            for tile in iter(lambda: f.read(1024), b""):
                a.require(len(tile) == 1024, "Partial FIT tile")
                keys.append(sha256(tile).hexdigest())
        runs = []
        for row in a.read(path / "runs.json"):
            a.require(
                all(7 <= i < len(keys) + 7 for i in row), "Invalid native tile address"
            )
            runs.append(tuple(keys[i - 7] for i in row))
        cfg = a.read(path / "architecture.json")
        a.require(
            not runs[0]
            and len(set(runs)) == len(runs)
            and all(r and WHITE not in r for r in runs[1:]),
            "Invalid native runs",
        )
        return cls(tuple(runs), set(runs), cfg["max_words"], cfg["max_gap"])


def segments(keys):
    words, gaps = [], []
    gap = 0
    for blank, group in groupby(keys, key=lambda k: k == WHITE):
        run = tuple(group)
        if blank:
            gap = len(run)
        else:
            words.append(run)
            gaps.append(gap)
            gap = 0
    return words, gaps + [gap]


def coverage(keys, bank):
    words, gaps = segments(keys)
    unknown = [i for i, w in enumerate(words) if w not in bank.inventory]
    large = [i for i, g in enumerate(gaps) if g > bank.max_gap]
    obstacles = []
    for name, hit in (
        ("word", bool(unknown)),
        ("gap", bool(large)),
        ("length", len(words) > bank.max_words),
        ("cap", len(keys) > 192),
    ):
        if hit:
            obstacles.append(name)
    return dict(
        words=len(words),
        unknown_positions=unknown,
        gap_overflow_positions=large,
        length_supported=len(words) <= bank.max_words,
        within_cap=len(keys) <= 192,
        fully_addressed=not obstacles,
        obstacles=obstacles,
    )


def trace(answer, keys, bank, passes):
    count = answer["predicted_words"]
    n = count + 1
    a.require(
        0 <= count <= bank.max_words
        and answer["passes"] == passes == len(answer["trace"]),
        "Canvas size",
    )
    remaining = set(range(n))
    frozen = {}
    for step, stage in enumerate(answer["trace"], 1):
        words, gaps, conf = stage["word_ids"], stage["gaps"], stage["confidence"]
        a.require(
            stage["pass"] == step
            and stage["active"] == [i in remaining for i in range(n)]
            and all(len(vals) == n for vals in (words, gaps, conf))
            and all(0 <= i < len(bank.runs) for i in words)
            and all(0 <= g <= bank.max_gap for g in gaps)
            and all(math.isfinite(v) for v in conf),
            "Invalid proposals",
        )
        a.require(
            all((words[i], gaps[i], conf[i]) == prior for i, prior in frozen.items()),
            "Previously committed proposal changed",
        )
        ordered = sorted(remaining, key=lambda i: (-conf[i], i))
        keep = (passes - step) * n // passes
        commits = ordered[: len(ordered) - keep]
        a.require(stage["commits"] == commits, "Unexpected refinement order")
        for i in commits:
            frozen[i] = (words[i], gaps[i], conf[i])
        remaining.difference_update(commits)
    a.require(
        not remaining
        and [frozen[i][0] for i in range(n)] == answer["word_ids"]
        and [frozen[i][1] for i in range(n)] == answer["gaps"],
        "Final trace differs",
    )
    drawn = []
    end = "no_eos"
    for w, g in zip(answer["word_ids"], answer["gaps"], strict=True):
        drawn.extend([WHITE] * g)
        drawn.extend(bank.runs[w])
        if len(drawn) > 192:
            drawn = drawn[:192]
            end = "cap"
            break
        if w == 0:
            end = "eos"
            break
    a.require(
        tuple(drawn) == keys
        and len(keys) == answer["length"]
        and end == answer["stop"],
        "Native output replay",
    )


def same_initial(four, one):
    a.require(
        four["predicted_words"] == one["predicted_words"]
        and all(
            four["trace"][0][k] == one["trace"][0][k]
            for k in ("word_ids", "gaps", "confidence")
        ),
        "Different first pass",
    )


def score_record(score, keys, bank):
    c = coverage(keys, bank)
    for key in (
        "words",
        "unknown_positions",
        "gap_overflow_positions",
        "length_supported",
        "within_cap",
        "fully_addressed",
    ):
        a.require(score[key] == c[key], "Incorrect candidate coverage for " + key)
    a.require(
        score["events"] == 1 + 2 * (c["words"] + 1)
        and math.isfinite(score["log_score"])
        and math.isclose(
            score["score"],
            score["log_score"] / score["events"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        )
        and score["strict_score"] == (score["score"] if c["fully_addressed"] else None),
        "Candidate score or support",
    )


def load_release(seal, panel_sha):
    r = json.loads(checked(PUBLIC / "reservation.json", panel_sha))
    pin(reg.PROTOCOL, reg.PROTOCOL_SHA)
    a.require(r["protocol_sha256"] == reg.PROTOCOL_SHA, "Different preregistration")
    f = json.loads(checked(RELEASE / "freeze.json", seal))
    for path, digest in f["bindings"].items():
        actual = (reg.ROOT / path).resolve()
        a.require(
            actual.is_relative_to(reg.ROOT)
            and actual.name
            not in {
                "references.jsonl.gz",
                "english_pngs.zip",
                "dev.references.jsonl.gz",
                "test.references.jsonl.gz",
            },
            "Unexpected target binding",
        )
        pin(actual, digest)
    expected = {
        str((PUBLIC / "reservation.json").relative_to(reg.ROOT)): panel_sha,
        str((reg.SOURCES / "preparation.json").relative_to(reg.ROOT)): r[
            "preparation_sha256"
        ],
    }
    a.require(
        all(f["bindings"].get(k) == v for k, v in expected.items()),
        "Missing assessment/data seal",
    )
    a.require(
        set(f["files"])
        == {p + n for p in ("", "kaikki_") for n in ("emissions.json", "pixels.zip")},
        "Release scope",
    )
    for name, h in f["files"].items():
        pin(RELEASE / name, h)
    bank = Bank.read(MODEL)
    a.require(bank == Bank.read(PERM), "Word bank differs across matched fits")
    roster = reg.roster(reg.SOURCES / "sources.jsonl", r["roster_sha256"])
    a.require(
        reg.select(roster) == r["panel"] and len(roster) == r["population"] == 128,
        "Wrong external roster",
    )
    cases = a.read(RELEASE / "emissions.json")["cases"]
    pixels = a.read_pixels(archive_path("external"))
    groups = defaultdict(list)
    for c, src in zip(cases, roster, strict=True):
        a.require(
            (c["id"], c["domain"], c["component"], c["source"])
            == (src["id"], src["domain"], src["component"], src["png_sha256"])
            and pixels[c["source"]]
            and set(c["arms"]) == set(ARMS),
            "External identity or arm mismatch",
        )
        for arm, reply in c["arms"].items():
            keys = pixels[reply["png"]]
            if arm in ("ordered", "genuine_free"):
                a.require(
                    len(keys) == reply["length"]
                    and len(keys) <= 192
                    and (
                        reply["stop"] == "eos"
                        or (reply["stop"] == "cap" and len(keys) == 192)
                    ),
                    "Prior length/stop",
                )
            else:
                trace(reply, keys, bank, 1 if arm == "one_step" else 4)
        same_initial(c["arms"]["four_step"], c["arms"]["one_step"])
        groups[c["domain"]].append(c)
    for group in groups.values():
        for c, donor in zip(group, group[1:] + group[:1], strict=True):
            a.require(
                c["arms"]["exchanged"]
                == dict(donor["arms"]["four_step"], donor_id=donor["id"]),
                "Wrong exchanged source",
            )
    legacy = json.loads(
        checked(reg.SOURCES / "kaikki_dev.json", r["kaikki_projection_sha256"])
    )["cases"]
    boards = a.read(RELEASE / "kaikki_emissions.json")["cases"]
    kp = a.read_pixels(archive_path("kaikki"))
    a.require(len(legacy) == 204, "Legacy roster count")
    for c, src in zip(boards, legacy, strict=True):
        a.require(
            c["id"] == src["id"]
            and c["head"] == src["head"]
            and kp[c["head"]]
            and c["candidates"] == src["candidates"]
            and len(c["candidates"]) == len(c["examples"]) == 2,
            "Legacy head/option mismatch",
        )
        for q, e in zip(c["examples"], src["examples"], strict=True):
            a.require(
                q["id"] == e["id"] and q["png"] == e["png"] and kp[q["png"]],
                "Legacy usage differs",
            )
            for name in FREE:
                reply = q[name]
                trace(reply, kp[reply["png"]], bank, 1 if name == "one_step" else 4)
            same_initial(q["free"], q["one_step"])
            for field in (
                c["head_scores"],
                c["head_permuted_scores"],
                q["scores"],
                q["permuted_scores"],
            ):
                for item, option in zip(field, c["candidates"], strict=True):
                    score_record(item, kp[option["png"]], bank)
    return dict(
        external=(cases, pixels, roster), kaikki=(boards, kp, legacy), bank=bank
    ), r


def hard_choice(values):
    vals = [-math.inf if s is None else s for s in values]
    return int(vals[1] > vals[0])


def signed(row, t):
    return None if None in row else row[t] - row[1 - t]


def diagnostic(board, targets, fit_name, measure):
    head_key, query_key = (
        ("head_scores", "scores")
        if fit_name == "genuine"
        else ("head_permuted_scores", "permuted_scores")
    )
    head = [s[measure] for s in board[head_key]]
    query = [[s[measure] for s in q[query_key]] for q in board["examples"]]
    cal = [
        [
            None if v is None or h is None else v - h
            for v, h in zip(row, head, strict=True)
        ]
        for row in query
    ]
    methods = {}
    for name, mat in (
        ("conditional", query),
        ("head_only", [head, head]),
        ("calibrated", cal),
        ("exchange_calibrated", cal[::-1]),
        ("first", [[0.0, 0.0], [0.0, 0.0]]),
    ):
        choices = [hard_choice(row) for row in mat]
        margins = [signed(row, t) for row, t in zip(mat, targets, strict=True)]
        hits = [j == t for j, t in zip(choices, targets, strict=True)]
        methods[name] = dict(
            choices=choices,
            margins=margins,
            individual=sum(hits),
            both=all(hits),
            D=None if None in margins else sum(margins),
            supported_options=[sum(v is not None for v in row) for row in mat],
            ties=[row[0] == row[1] for row in mat],
        )
    return methods


def ledger(path, rows):
    raw = b"".join(
        (
            json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        for r in rows
    )
    a.save(path, gzip.compress(raw, mtime=0))
    return a.hashfile(path)


def output(reply, keys, targets, fit):
    return dict(
        png=reply["png"],
        stop=reply["stop"],
        length=len(keys),
        verbatim_fit=keys in fit,
        predicted_words=reply.get("predicted_words"),
        exact=bool(keys) and reply["stop"] == "eos" and keys in targets,
    )


def external_scores(batch, bank, refs, fit):
    cases, pixels, _ = batch
    records, raw_targets = [], []
    for c, ref in zip(cases, refs, strict=True):
        a.require(c["id"] == ref.id, "Wrong external reference order")
        alts = []
        targets = set()
        for addr, seq, png in zip(
            ref.original_ids, ref.target_keys, ref.target_pngs, strict=True
        ):
            keys = tuple(seq)
            a.require(keys and reg.old.ink_keys(png) == keys, "Native target readback")
            targets.add(keys)
            ident = sha256(png).hexdigest()
            alts.append(
                dict(
                    original_id=addr,
                    target_png=ident,
                    cells=len(keys),
                    **coverage(keys, bank),
                )
            )
            raw_targets.append(
                dict(id=c["id"], original_id=addr, target_png=ident, keys=keys)
            )
        arms = {
            k: output(f, pixels[f["png"]], targets, fit) for k, f in c["arms"].items()
        }
        records.append(
            dict(id=c["id"], source=c["source"], alternatives=alts, arms=arms)
        )
    return records, raw_targets


def arm_summary(rows):
    return dict(
        n=len(rows),
        exact=sum(r["exact"] for r in rows),
        stops=dict(Counter(r["stop"] for r in rows)),
        empty=sum(not r["length"] for r in rows),
        cells=a.lengths([r["length"] for r in rows]),
        predicted_words=a.lengths([r["predicted_words"] for r in rows])
        if all(r["predicted_words"] is not None for r in rows)
        else None,
        verbatim_fit=sum(r["verbatim_fit"] for r in rows),
        distinct_png=len({r["png"] for r in rows}),
    )


def external_summary(rows):
    alts = [a for r in rows for a in r["alternatives"]]
    return dict(
        sources=len(rows),
        alternatives=len(alts),
        missing_sources=sum(not r["alternatives"] for r in rows),
        arms={k: arm_summary([r["arms"][k] for r in rows]) for k in ARMS},
        canonical_alternatives=sum(a["fully_addressed"] for a in alts),
        canonical_sources=sum(
            any(a["fully_addressed"] for a in r["alternatives"]) for r in rows
        ),
        obstacle_combinations=dict(
            Counter("+".join(a["obstacles"]) or "addressed" for a in alts)
        ),
        word_occurrences=sum(a["words"] for a in alts),
        unknown_occurrences=sum(len(a["unknown_positions"]) for a in alts),
        canonical_predicted_count_sources={
            k: sum(
                any(
                    a["fully_addressed"]
                    and a["words"] == r["arms"][k]["predicted_words"]
                    for a in r["alternatives"]
                )
                for r in rows
            )
            for k in ("four_step", "one_step", "permuted_ink", "exchanged")
        },
    )


def legacy_scores(batch, refs, fit):
    boards, pixels, _ = batch
    rows = []
    for c, ref in zip(boards, refs, strict=True):
        targets = ref["targets"]
        a.require(
            c["id"] == ref["id"] and sorted(targets) == [0, 1],
            "Missing or inconsistent legacy attachment",
        )
        options = [pixels[v["png"]] for v in c["candidates"]]
        free = []
        for q, t in zip(c["examples"], targets, strict=True):
            free.append(
                dict(
                    id=q["id"],
                    response={
                        k: output(q[k], pixels[q[k]["png"]], {options[t]}, fit)
                        for k in FREE
                    },
                )
            )
        rows.append(
            dict(
                id=c["id"],
                targets=targets,
                free=free,
                candidates=[o["png"] for o in c["candidates"]],
                readout={
                    fit_name: {
                        prop: diagnostic(c, targets, fit_name, score_key)
                        for prop, score_key in (
                            ("strict", "strict_score"),
                            ("collapsed", "score"),
                        )
                    }
                    for fit_name in ("genuine", "permuted")
                },
            )
        )
    return rows


def legacy_summary(rows):
    metrics = {}
    for fit_name, measures in rows[0]["readout"].items():
        metrics[fit_name] = {}
        for prop, methods in measures.items():
            out = {}
            for mode in methods:
                rs = [row["readout"][fit_name][prop][mode] for row in rows]
                ds = [r["D"] for r in rs if r["D"] is not None]
                out[mode] = dict(
                    both=sum(r["both"] for r in rs),
                    individual=sum(r["individual"] for r in rs),
                    ties=sum(sum(r["ties"]) for r in rs),
                    option_support=dict(
                        Counter(i for r in rs for i in r["supported_options"])
                    ),
                    finite_heads=len(ds),
                    both_on_finite=sum(r["both"] for r in rs if r["D"] is not None),
                    individual_on_finite=sum(
                        r["individual"] for r in rs if r["D"] is not None
                    ),
                    positive_D=sum(d > 0 for d in ds),
                    zero_D=sum(d == 0 for d in ds),
                    mean_D=math.fsum(ds) / len(ds) if ds else None,
                )
            metrics[fit_name][prop] = out
    return dict(
        heads=len(rows),
        queries=2 * len(rows),
        readout=metrics,
        free={
            k: arm_summary([q["response"][k] for r in rows for q in r["free"]])
            for k in FREE
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--reservation-sha256", required=True)
    args = p.parse_args()
    batches, _ = load_release(args.freeze_sha256, args.reservation_sha256)
    from scripts.etym import word_translation_sources as data
    from scripts.etym import visual_translation_partition as train
    from scripts.etym import prepare_kaikki_chinese_senses as senses

    fit = {r.en for r in train.train()}
    refs = data.references(
        freeze_path=RELEASE / "freeze.json", freeze_sha256=args.freeze_sha256
    )
    ext, targets = external_scores(batches["external"], batches["bank"], refs, fit)
    ka = legacy_scores(batches["kaikki"], senses.dev_refs(), fit)
    full = (
        reg.ROOT / "artifacts/visual_word_translation_assessment/target_cells.jsonl.gz"
    )
    pins = {
        name: ledger(PUBLIC / name, rows)
        for name, rows in (("external.jsonl.gz", ext), ("kaikki.jsonl.gz", ka))
    }
    a.save(
        PUBLIC / "scores.json",
        a.encode(
            dict(
                freeze_sha256=args.freeze_sha256,
                reservation_sha256=args.reservation_sha256,
                private_target_cells_sha256=ledger(full, targets),
                files=pins,
                external=external_summary(ext),
                kaikki=legacy_summary(ka),
            )
        ),
    )


if __name__ == "__main__":
    main()
