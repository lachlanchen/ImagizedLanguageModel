"""Native structural fixtures for the registered directed-substitution writer."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations, product
import json
import subprocess
import sys
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from ilm.visual_lm.tla_analogical_writer import EgyptianWriter
from scripts.check_tla_analogy_trace import (
    Recount,
    Template,
    cells,
    difference,
    paired_counts,
)
from scripts.etym import tla_translation_data as native
from scripts.train_tla_analogy import build


def egypt(code):
    """Use different hieroglyph tiles for symbols in a constructed frame."""
    return "".join(chr(0x13000 + ord(c) - ord("A")) if c != " " else c for c in code)


def fixture(
    path,
    *,
    target=" Der  Mann kommt.",
    old="Mann",
    new="Frau",
    group="w1",
    old_query="X",
    new_query="Y",
    witnesses=True,
    second=False,
):
    palette = {}

    def encode(text, side):
        return native.encode(egypt(text) if side == "source" else text, side, palette)

    rows = []

    def row(i, comp, source, german):
        rows.append(
            native.TrainRow(
                i, encode(source, "source"), encode(german, "target"), comp, german
            )
        )

    row("base", "d", f"AB CDE{old_query}FGH IJ", target)
    if witnesses:
        before, after = "als " + old + " erkannt", "als " + new + " erkannt"
        row("before", group, "KXL", before)
        row("after", group, "KYL", after)
        if second:
            row("before-copy", "duplicate-context", "KXL", before)
            row("after-copy", "duplicate-context", "KYL", after)
            row("before-2", "independent", "MXN", before)
            row("after-2", "independent", "MYN", after)
    query = encode(f"AB CDE{new_query}FGH IJ", "source")
    png = native.pack(query, palette)
    build(rows, palette, path)
    writer = EgyptianWriter.load(path)
    disk = Recount.load(path / "bank.json.gz")
    # In these banks the 32-neighbor cap cannot bind. A positive n-gram
    # overlap is equivalent to a shared nonwhite cell (unigrams are included).
    allrows = [Template(r.id, r.component, cells(r.source), r.target) for r in rows]
    pairs = (
        (a, b, None)
        for a, b in permutations(allrows, 2)
        if a.source != b.source and (set(a.source) & set(b.source)) - {None}
    )
    full = Recount(allrows, pairs)
    return png, writer.predict_all(png), disk, full


def exhaustive_addresses():
    sequences = [word for n in range(1, 6) for word in product(range(2), repeat=n)]
    count = Counter()
    for a, b in product(sequences, repeat=2):
        admitted = []
        # Enumerate frames directly, independent of the greedy difference algorithm.
        for p in range(min(len(a), len(b))):
            for s in range(min(len(a), len(b)) - p):
                old, new = a[p : len(a) - s], b[p : len(b) - s]
                if (
                    p + s
                    and a[:p] == b[:p]
                    and a[len(a) - s :] == b[len(b) - s :]
                    and old[0] != new[0]
                    and old[-1] != new[-1]
                ):
                    admitted.append((p, p + len(old), p + len(new)))
        diff = difference(a, b)
        expected = (
            [(len(diff.left), len(a) - len(diff.right), len(b) - len(diff.right))]
            if diff.eligible(None, 8)
            else []
        )
        assert admitted == expected
        count["complete_before_after_pairs"] += 1
        if admitted:
            count["admitted"] += 1
            if sum(a[i : i + len(diff.old)] == diff.old for i in range(len(a))) > 1:
                count["repeated_old_span"] += 1
    return count


def synthetic_replay():
    specs = [
        ("replicated_support", {}, "supported"),
        (
            "reverse",
            dict(old_query="Y", new_query="X", target=" Der  Frau kommt."),
            "supported",
        ),
        ("component", dict(group="d"), "no_independent_witness"),
        ("missing_old", dict(target="Der Schreiber kommt."), "old_span_absent"),
        ("repeated_tie", dict(target="Wer Mann wer Mann wer"), "tied_distinct_outputs"),
        (
            "boundary_breaks_tie",
            dict(target="als Mann erkannt und als Mann gerufen"),
            "supported",
        ),
        ("unseen_sign", dict(new_query="Z"), "no_independent_witness"),
        ("identical_query", dict(new_query="X"), "exact_source"),
        ("no_rule", dict(witnesses=False), "no_independent_witness"),
        ("longer_replacement", dict(new="eine Frau"), "supported"),
    ]
    result = {}
    with TemporaryDirectory() as tmp:
        for name, kwargs, reason in specs:
            png, modes, bank, full = fixture(
                Path(tmp) / name, second=(name == "replicated_support"), **kwargs
            )
            reports = {}
            for mode, value in modes.items():
                assert mode == value["mode"] and value["training_id"] == "base"
                args = (png, value, value["base_png"], value["png"])
                reports[mode] = bank.check(*args)
                assert reports[mode] == full.check(*args)
            v = modes["edited"]
            replay = reports["edited"]
            assert replay["reason"] == reason, (name, replay)
            if name == "replicated_support":
                assert (replay["support"], replay["witnesses"]) == (2, 5)
                # The same authenticated prediction cannot certify a different
                # direction, address, evidence roster, distinct-frame count or pixel strip.
                reject = []
                mutations = {
                    "direction": lambda t: t.update(authentic_replacement=[]),
                    "address": lambda t: t.update(target_old=[0, 1]),
                    "missing_witness": lambda t: t["witness_ids"].pop(),
                    "inflated_support": lambda t: t.update(support=5),
                }
                for label, mutation in mutations.items():
                    altered = deepcopy(v)
                    mutation(altered["trace"])
                    with pytest.raises(ValueError):
                        full.check(png, altered, v["base_png"], v["png"])
                    reject.append(label)
                with pytest.raises(ValueError):
                    full.check(png, v, v["base_png"], v["base_png"])
                reject.append("wrong_output")
            if name == "repeated_tie":
                assert replay["best_surfaces"] == replay["best_placements"] == 2
            if name == "boundary_breaks_tie":
                assert replay["placements"] == 2 and replay["best_placements"] == 1
            result[name] = dict(
                source_sha256=sha256(png).hexdigest(),
                donor_sha256=sha256(v["base_png"]).hexdigest(),
                emitted_sha256=sha256(v["png"]).hexdigest(),
                modes=reports,
            )
    ledger = [
        dict(id=str(i), changed=changed, source_correct=r, accept_copy=c, accept_edit=e)
        for i, (changed, r, c, e) in enumerate(
            [
                (True, True, False, True),
                (True, True, False, True),
                (True, False, True, False),
                (False, None, True, True),
                (True, None, False, False),
            ]
        )
    ]
    counts = paired_counts(ledger)
    assert counts["net"] == 1 and counts["conservative_floor"] == 0
    return dict(
        fixtures=result,
        altered_records_rejected=reject,
        illustrative_paired_ledger=counts,
    )


def test_frozen_release_command(tmp_path):
    bank_dir = tmp_path / "models/tla_analogical_writer"
    png, modes, _, _ = fixture(bank_dir)
    archive = {}

    def store(raw):
        key = sha256(raw).hexdigest()
        archive[key + ".png"] = raw
        return key

    arms = {}
    for arm, mode in (("learned", "edited"), ("nearest", "retrieval")):
        value = dict(modes[mode])
        for member in ("png", "base_png"):
            value[member] = store(value[member])
        arms[arm] = value
    cases = [
        dict(
            id="opaque-synthetic",
            component="synthetic-component",
            source=store(png),
            arms=arms,
        )
    ]
    members = {}
    for prefix in ("", "test_"):
        p = tmp_path / (prefix + "emissions.json")
        p.write_text(json.dumps(dict(cases=cases)))
        members[p.name] = native.file_hash(p)
        p = tmp_path / (prefix + "pixels.zip")
        with ZipFile(p, "w") as writer:
            for name, data in archive.items():
                writer.writestr(name, data)
        members[p.name] = native.file_hash(p)
    bank = bank_dir / "bank.json.gz"
    seal = tmp_path / "freeze.json"
    seal.write_text(
        json.dumps(
            dict(
                files=members,
                bindings={str(bank.relative_to(tmp_path)): native.file_hash(bank)},
            )
        )
    )
    cli = [
        sys.executable,
        "-m",
        "scripts.check_tla_analogy_trace",
        "release",
        "--root",
        str(tmp_path),
        "--seal",
        str(seal),
        "--sha256",
        native.file_hash(seal),
    ]
    report = json.loads(subprocess.check_output(cli))
    for cohort in report["cohorts"].values():
        assert cohort["cases"][0]["edit"] == arms["learned"]["png"]
        assert cohort["reasons"] == {"supported": 1}
    (tmp_path / "emissions.json").write_text("[]")
    altered = subprocess.run(cli, capture_output=True)
    assert altered.returncode != 0 and b"Altered cohort member" in altered.stderr


def test_directed_native_traces():
    synthetic_replay()


def test_exhaustive_addresses():
    assert exhaustive_addresses()["admitted"] > 0


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                scope="Constructed native strips; no corpus rows or meaning grades.",
                exhaustive=exhaustive_addresses(),
                **synthetic_replay(),
            ),
            indent=2,
        )
    )
