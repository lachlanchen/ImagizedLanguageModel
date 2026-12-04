"""Score authenticated open-canvas word probabilities on the fixed retrospective families."""

import argparse
import gzip
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm import masked_count_definition as closed
from scripts.etym import masked_count_definition_data as data
from scripts.etym import masked_count_definition_references as guard
from scripts.etym.affix_definition_data import (
    check,
    digest,
    read,
    records,
    sha,
    validate_release,
)
from scripts.train_definition_count import encode

OPEN = guard.NATIVE.with_name("open_count_canvas")
OUT = OPEN.with_name("open_count_canvas_score")
OLD_SCORE = OPEN.with_name("masked_count_reference")
OLD_SCORE_SHA = "82dd4911ca7a736d98fa0ea5b9f7f44107d65bdefa30633755f04f18ee414c81"
CLOSED_SHA = "217c8a40f053681c26e9b6ed170772fec67d93840244e096915ce8014eb38362"
PROTOCOL = data.data.ROOT / "references/open_canvas_protocol.md"
PROTOCOL_SHA = "3020f307e92ed998b2aefd86269c7434b5a562c3048ce68e182d8d61b6a5f97b"
SEED = 20261217
DRAWS = 10000
ARMS = (*closed.MODES, "autoregressive")


def split_summary(rows):
    families = sorted((r for r in rows if r["senses"]), key=lambda r: r["group"])
    senses = [s for r in families for s in r["senses"]]
    check(
        len(families) == len({r["group"] for r in families}) and families,
        "Missing or duplicated reference family",
    )
    cells = sum(s["cells_with_stop"] for s in senses)
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(len(families), size=(DRAWS, len(families)), dtype=np.int32)
    family_rates = {
        m: np.array(
            [
                sum(s["bits"][m] for s in r["senses"])
                / sum(s["cells_with_stop"] for s in r["senses"])
                for r in families
            ]
        )
        for m in ARMS
    }
    arms = {}
    for mode in ARMS:
        bits = sum(s["bits"][mode] for s in senses)
        arms[mode] = dict(
            bits=bits,
            bits_per_cell=bits / cells,
            finite_senses=sum(math.isfinite(s["bits"][mode]) for s in senses),
            equal_family_bpc=float(family_rates[mode].mean()),
        )
    comparisons = {}
    for m in closed.MODES:
        differences = family_rates[m] - family_rates["autoregressive"]
        lo, hi = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
        comparisons[m] = dict(
            mean_family_bpc_difference=float(differences.mean()),
            ci95=[float(lo), float(hi)],
            families_lower=int((differences < 0).sum()),
            families_equal=int((differences == 0).sum()),
            families_higher=int((differences > 0).sum()),
        )
    return dict(
        enrolled=len(rows),
        reference_families=len(families),
        unavailable_families=len(rows) - len(families),
        senses=len(senses),
        cells_with_stop=cells,
        word_positions=sum(s["words"] for s in senses),
        formerly_unwritable_word_positions=sum(
            len(s["closed_zero_word_positions"]) for s in senses
        ),
        arms=arms,
        open_minus_autoregressive=comparisons,
    )


def check_numbers(x, y, context):
    check(math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-12), context)
    return abs(x - y)


def score_sense(source, text, publisher, prior, model, ar, session, old_session):
    raw = ink.answer(text)
    words = native.target_words(raw)
    cells = len(text) + 1
    check(
        digest(raw) == prior["target_png_sha256"]
        and digest(text.encode()) == prior["utf8_sha256"]
        and cells == prior["cells_with_stop"]
        and len(words) == prior["words"]
        and cells == sum(map(len, words)) + len(words),
        "Different reference spelling or length",
    )
    coordinates = [
        {k: a[k] for k in ("jsonl_sha256", "line", "sense", "gloss")} for a in publisher
    ]
    check(coordinates == prior["coordinates"], "Different publisher address")
    length_p = float(session.lengths()[len(words) - 1])
    check(
        length_p == prior["length_probability"] and length_p > 0,
        "Unexpected change in fitted length support",
    )
    length_bits = -math.log2(length_p)
    bits = {"autoregressive": ar.score(native.Page.read(source["png"]), words)}
    ar_drift = check_numbers(
        bits["autoregressive"],
        prior["bits"]["autoregressive"],
        "Changed original autoregressive score",
    )
    traces = {}
    closed_comparison = {}
    max_law_drift = max_score_drift = 0.0
    for mode in closed.MODES:
        partial = [None] * len(words)
        trace = []
        missing = []
        for _ in words:
            pos, law = session.select(partial, mode)
            check(partial[pos] is None, "Repeated reveal site")
            word = words[pos]
            logp = float(law.log2prob(word))
            check(
                math.isfinite(logp) and logp <= 0,
                "Invalid log probability at a clamped site",
            )
            # Independently mix the original closed posterior and the full AR spelling process.
            distribution = old_session.posterior(partial, pos)
            key = old_session.index.get(word)
            p = float(distribution[key]) if key is not None else 0.0
            if p == 0:
                missing.append(pos)
            lexical = math.log2(63 / 64) + math.log2(p) if p else -math.inf
            expected = float(np.logaddexp2(lexical, ar.open_log(word) - 6))
            max_law_drift = max(
                max_law_drift,
                check_numbers(logp, expected, "Incorrect mixed word mass"),
            )
            trace.append(dict(position=pos, bits=-logp))
            partial[pos] = word
        check(
            sorted(missing) == prior["zero_word_positions"],
            "Unexpected change in closed word actions",
        )
        if mode == "left":
            check(
                [t["position"] for t in trace] == list(range(len(words))),
                "Left reveal order changed",
            )
        total = length_bits + math.fsum(t["bits"] for t in trace)
        bits[mode] = model.score(source["png"], words, mode)
        max_score_drift = max(
            max_score_drift,
            check_numbers(
                total, bits[mode], "Actual sequence score differs from traced product"
            ),
        )
        traces[mode] = trace
        if prior["supported"][mode]:
            prior_canvas = [None] * len(words)
            positions = []
            closed_word_bits = []
            for _ in words:
                j, p_old = old_session.select(prior_canvas, mode)
                word = words[j]
                closed_word_bits.append(-math.log2(p_old[old_session.index[word]]))
                positions.append(j)
                prior_canvas[j] = word
            original = prior["bits"][mode]
            check_numbers(
                original,
                length_bits + math.fsum(closed_word_bits),
                "Different closed-canvas score",
            )
            closed_comparison[mode] = dict(
                closed_bits=original,
                open_minus_closed_bits=bits[mode] - original,
                closed_positions=positions,
                same_reveal_order=positions == [t["position"] for t in trace],
            )
    return dict(
        utf8_sha256=prior["utf8_sha256"],
        target_png_sha256=prior["target_png_sha256"],
        coordinates=coordinates,
        cells_with_stop=cells,
        words=len(words),
        length_probability=length_p,
        length_bits=length_bits,
        bits=bits,
        closed_zero_word_positions=prior["zero_word_positions"],
        trace=traces,
        previously_finite=closed_comparison,
        max_ar_replay_bits_difference=ar_drift,
        max_log2_mixture_difference=max_law_drift,
        max_sequence_score_difference=max_score_drift,
    )


def verify_open(pin):
    original = read(OLD_SCORE / "result.json", OLD_SCORE_SHA)
    check(
        original["native_sha256"] == CLOSED_SHA
        and original["source_sha256"] == data.SOURCES_SHA256,
        "Wrong prior result",
    )
    seal = validate_release(
        OPEN,
        pin,
        {"emissions.jsonl.gz", "pixels.zip", "cost.json"},
        {
            PROTOCOL: PROTOCOL_SHA,
            guard.NATIVE / "freeze.json": CLOSED_SHA,
            data.data.ROOT / "ilm/open_count_canvas.py": sha(
                data.data.ROOT / "ilm/open_count_canvas.py"
            ),
            data.data.ROOT
            / "models/open_count_canvas/spelling.json": "923f36e6ab4a6ace0a8f139bbbc0f280dc3d07aadb42d8fb2be4fa8c0c964784",
            guard.MODEL: original["fit_sha256"],
            guard.AUTOREGRESSIVE: guard.AR_SHA256,
            guard.AVAILABILITY: guard.AVAILABILITY_SHA256,
        },
    )
    sources = (r for split in data.data.SPLITS for r in data.inputs(split))
    ledger = records(OPEN / "emissions.jsonl.gz", seal["files"]["emissions.jsonl.gz"])
    with ZipFile(OPEN / "pixels.zip") as images:
        for row, out in zip(sources, ledger, strict=True):
            check(
                all(row[k] == out[k] for k in (*guard.KEYS, "source"))
                and images.read(row["source"] + ".png") == row["png"],
                "Wrong open source or order",
            )
            check(set(out["arms"]) == set(closed.MODES), "Incomplete open arms")
            for arm in out["arms"].values():
                img = images.read(arm["png"] + ".png")
                check(
                    digest(img) == arm["png"] and ink.read_answer(img) == arm["text"],
                    "Open output address mismatch",
                )
    guard.authenticate(CLOSED_SHA)
    return original, seal


def limits():
    cgroup = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::")[-1].lstrip("/")
    mem = {
        k: (cgroup / k).read_text().strip()
        for k in ("memory.max", "memory.swap.max", "memory.peak", "memory.swap.peak")
    }
    check(
        len(os.sched_getaffinity(0)) == 1
        and mem["memory.max"] != "max"
        and int(mem["memory.max"]) <= 2**31
        and mem["memory.swap.max"] == "0",
        "Expected one CPU, 2 GiB maximum, zero swap",
    )
    return mem


def run(pin):
    limits()
    if OUT.exists():
        raise FileExistsError(OUT)
    started, cpu = monotonic(), process_time()
    original, seal = verify_open(pin)
    from ilm import open_count_canvas

    model = open_count_canvas.Model.load()
    ar = native.Model.load(guard.AUTOREGRESSIVE.parent, "ordered")
    old = closed.Model.load(guard.MODEL.parent)
    originals = records(OLD_SCORE / "rows.jsonl.gz", original["rows_sha256"])
    rows = []
    for split in data.data.SPLITS:
        for source, ref in zip(
            data.inputs(split), data.references(split, CLOSED_SHA), strict=True
        ):
            before = next(originals)
            check(
                all(source[k] == before[k] == ref[k] for k in guard.KEYS)
                and source["source"] == before["source"]
                and ref["available"] == before["available"],
                "Wrong target family",
            )
            session = model.session(source["png"])
            old_session = old.session(source["png"])
            senses = [
                score_sense(source, t, a, s, model, ar, session, old_session)
                for t, a, s in zip(
                    ref["definitions"], ref["addresses"], before["senses"], strict=True
                )
            ]
            rows.append(
                {k: source[k] for k in (*guard.KEYS, "source")}
                | dict(available=ref["available"], senses=senses)
            )
    check(
        next(originals, None) is None and len(rows) == 48, "Incomplete reference join"
    )
    all_senses = [s for r in rows for s in r["senses"]]
    summaries = {
        s: split_summary([r for r in rows if r["split"] == s]) for s in data.data.SPLITS
    }
    finite = [s for s in all_senses if s["previously_finite"]]
    check(
        len(finite) == original["combined"]["common_senses"]
        and len(all_senses) == original["combined"]["senses"],
        "Support comparison omitted a sense",
    )
    same_old = {}
    for m in closed.MODES:
        cells = sum(s["cells_with_stop"] for s in finite)
        original_bits = sum(s["previously_finite"][m]["closed_bits"] for s in finite)
        new_bits = sum(s["bits"][m] for s in finite)
        same_old[m] = dict(
            senses=len(finite),
            cells_with_stop=cells,
            closed_bits=original_bits,
            open_bits=new_bits,
            open_minus_closed_bpc=(new_bits - original_bits) / cells,
            same_reveal_order=sum(
                s["previously_finite"][m]["same_reveal_order"] for s in finite
            ),
        )
    with TemporaryDirectory(dir=OUT.parent) as directory:
        stage = Path(directory) / "score"
        stage.mkdir()
        path = stage / "rows.jsonl.gz"
        path.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        result = dict(
            open_freeze_sha256=pin,
            closed_freeze_sha256=CLOSED_SHA,
            old_score_sha256=OLD_SCORE_SHA,
            old_rows_sha256=original["rows_sha256"],
            source_sha256=data.SOURCES_SHA256,
            reference_sha256=original["private_references_sha256"],
            protocol_sha256=PROTOCOL_SHA,
            emissions_sha256=seal["files"]["emissions.jsonl.gz"],
            score_code_sha256=sha(Path(__file__)),
            rows_sha256=sha(path),
            splits=summaries,
            old_common=same_old,
            maximum_ar_replay_drift_bits=max(
                s["max_ar_replay_bits_difference"] for s in all_senses
            ),
            maximum_log2_mixture_drift=max(
                s["max_log2_mixture_difference"] for s in all_senses
            ),
            maximum_sequence_score_drift_bits=max(
                s["max_sequence_score_difference"] for s in all_senses
            ),
            bootstrap=dict(
                seed_per_split=SEED,
                draws=DRAWS,
                generator="PCG64",
                dtype="int32",
                order="lexicographic group ID",
                weight="equal family; sum sense bits / sum sense cells",
                interval="paired percentile, linear 2.5% and 97.5%",
            ),
            resources=dict(
                cgroup=limits(),
                affinity=sorted(os.sched_getaffinity(0)),
                elapsed_seconds=monotonic() - started,
                cpu_seconds=process_time() - cpu,
            ),
        )
        (stage / "result.json").write_bytes(
            (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
        )
        stage.rename(OUT)
    print(sha(OUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-sha256", required=True)
    run(parser.parse_args().open_sha256)
