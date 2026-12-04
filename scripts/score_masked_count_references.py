"""Measure sealed target support and target-clamped likelihood on the registered cohort."""

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm import masked_count_definition as canvas
from scripts.etym import masked_count_definition_data as data
from scripts.etym import masked_count_definition_references as gate
from scripts.etym.affix_definition_data import check, digest, records, sha
from scripts.train_definition_count import encode

OUT = gate.NATIVE.with_name("masked_count_reference")
PROTOCOL = data.data.ROOT / "references/masked_count_reference_protocol.md"
PROTOCOL_SHA = "e198f68db5fd095f50ae6ef97487053160e81c2a2f16154d849be7885a5fd37f"
ARMS = (*canvas.MODES, "autoregressive")


def inspect_sense(
    src, definition, addresses, model, autoregressive, session, supported_words
):
    image = ink.answer(definition)
    words = native.target_words(image)
    length = len(words)
    cells = len(definition) + 1
    check(
        ink.read_answer(image) == definition
        and sum(map(len, words)) + max(0, length - 1) + 1 == cells,
        "Cell count or native reference changed",
    )
    in_range = 1 <= length <= canvas.MAX_WORDS
    length_p = float(session.lengths()[length - 1]) if in_range else 0.0
    missing = [j for j, w in enumerate(words) if w not in supported_words]
    bits = {mode: model.score(src["png"], words, mode) for mode in canvas.MODES}
    bits["autoregressive"] = autoregressive.score(native.Page.read(src["png"]), words)
    finite = {mode: math.isfinite(b) for mode, b in bits.items()}
    check(
        all(finite[m] == (length_p > 0 and not missing) for m in canvas.MODES),
        "Canvas support differs from length and legal global actions",
    )
    check(
        all(not math.isnan(b) and b >= 0 for b in bits.values()), "Invalid probability"
    )
    return dict(
        target_png_sha256=digest(image),
        utf8_sha256=digest(definition.encode()),
        coordinates=[
            {k: a[k] for k in ("jsonl_sha256", "line", "sense", "gloss")}
            for a in addresses
        ],
        words=length,
        cells_with_stop=cells,
        length_in_range=in_range,
        length_probability=length_p,
        zero_word_positions=missing,
        zero_word_type_hashes=sorted({digest(words[j]) for j in missing}),
        supported=finite,
        zero_probability={m: not finite[m] for m in ARMS},
        bits={m: (bits[m] if finite[m] else None) for m in ARMS},
    )


def summarize(rows):
    senses = [s for r in rows for s in r["senses"]]
    common = [s for s in senses if all(s["supported"].values())]
    cells = sum(s["cells_with_stop"] for s in common)
    arms = {}
    for m in ARMS:
        own = [s for s in senses if s["supported"][m]]
        bits = sum(s["bits"][m] for s in common)
        arms[m] = dict(
            finite_senses=len(own),
            zero_probability_senses=len(senses) - len(own),
            families_with_finite_sense=sum(
                any(s["supported"][m] for s in r["senses"]) for r in rows
            ),
            finite_cells_including_stop=sum(s["cells_with_stop"] for s in own),
            common_bits=bits,
            common_bits_per_cell=bits / cells if cells else None,
        )
    return dict(
        enrolled=len(rows),
        reference_available=sum(r["available"] for r in rows),
        senses=len(senses),
        chosen_length_matches_any_sense=sum(
            r["matches_reference_length"] for r in rows
        ),
        outside_length_range=sum(not s["length_in_range"] for s in senses),
        in_range_zero_length_probability=sum(
            s["length_in_range"] and s["length_probability"] == 0 for s in senses
        ),
        senses_with_missing_words=sum(bool(s["zero_word_positions"]) for s in senses),
        missing_word_positions=sum(len(s["zero_word_positions"]) for s in senses),
        distinct_missing_word_types=len(
            {t for s in senses for t in s["zero_word_type_hashes"]}
        ),
        common_senses=len(common),
        common_cells_including_stop=cells,
        common_families=sum(
            any(all(s["supported"].values()) for s in r["senses"]) for r in rows
        ),
        arms=arms,
    )


def run(pin):
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    check(sha(PROTOCOL) == PROTOCOL_SHA, "Registered endpoint changed")
    if OUT.exists():
        raise FileExistsError(OUT)
    started, cpu = monotonic(), process_time()
    eligibility = gate.authenticate(pin)
    release = data.data.read(gate.NATIVE / "freeze.json", pin)
    ledger = iter(
        records(
            gate.NATIVE / "emissions.jsonl.gz", release["files"]["emissions.jsonl.gz"]
        )
    )
    model = canvas.Model.load(gate.MODEL.parent)
    ar = native.Model.load(gate.AUTOREGRESSIVE.parent, "ordered")
    rows = []
    for split in data.data.SPLITS:
        for src, ref in zip(
            data.inputs(split), data.references(split, pin), strict=True
        ):
            emission = next(ledger)
            check(src["id"] == ref["id"] == emission["id"], "Detached source")
            session = model.session(src["png"])
            plan = int(session.lengths().argmax()) + 1
            check(
                all(
                    emission["arms"][m]["planned_length"] == plan for m in canvas.MODES
                ),
                "Different fitted length",
            )
            # Every observed action occurs in the positive global count component.
            # Interpolation retains it for every history. Prune illegal source routes.
            indices = session.action_to_word[model.root.actions[model.root.counts > 0]]
            support = {session.surfaces[i] for i in indices if i >= 0}
            senses = [
                inspect_sense(src, d, addresses, model, ar, session, support)
                for d, addresses in zip(
                    ref["definitions"], ref["addresses"], strict=True
                )
            ]
            rows.append(
                {k: src[k] for k in ("id", "group", "split", "ordinal", "source")}
                | dict(
                    available=ref["available"],
                    chosen_length=plan,
                    matches_reference_length=any(s["words"] == plan for s in senses),
                    senses=senses,
                )
            )
    check(
        next(ledger, None) is None
        and len(rows) == len({r["group"] for r in rows}) == 48,
        "Incomplete panel",
    )
    summaries = {
        s: summarize([r for r in rows if r["split"] == s]) for s in data.data.SPLITS
    }
    check(
        all(
            v["senses"] == eligibility["counts"][s]["verified_definitions"]
            for s, v in summaries.items()
        ),
        "Lost a definition",
    )
    cgroup = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::")[-1].lstrip("/")
    limits = {
        k: (cgroup / k).read_text().strip()
        for k in ("memory.max", "memory.peak", "memory.swap.max", "memory.swap.peak")
    }
    check(
        limits["memory.max"] != "max"
        and int(limits["memory.max"]) <= 2**31
        and limits["memory.swap.max"] == "0",
        "Use a 2 GiB zero-swap service",
    )
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "scored"
        stage.mkdir()
        ledger_path = stage / "rows.jsonl.gz"
        ledger_path.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        result = dict(
            native_sha256=pin,
            availability_sha256=gate.AVAILABILITY_SHA256,
            source_sha256=data.SOURCES_SHA256,
            reservation_sha256=gate.RESERVATION_SHA256,
            private_references_sha256=eligibility["private_references_sha256"],
            protocol_sha256=PROTOCOL_SHA,
            fit_sha256=sha(gate.MODEL),
            autoregressive_fit_sha256=gate.AR_SHA256,
            score_code_sha256=sha(Path(__file__)),
            rows_sha256=sha(ledger_path),
            splits=summaries,
            combined=summarize(rows),
            resources=dict(
                affinity=sorted(os.sched_getaffinity(0)),
                elapsed_seconds=monotonic() - started,
                cpu_seconds=process_time() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cgroup=limits,
            ),
        )
        (stage / "result.json").write_bytes(
            (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
        )
        stage.rename(OUT)
    print(sha(OUT / "result.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    run(p.parse_args().freeze_sha256)
