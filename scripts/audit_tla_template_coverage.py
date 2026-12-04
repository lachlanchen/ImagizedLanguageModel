"""Count all translations whose templates allow a witnessed change for each original image."""

import argparse
from collections import Counter
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from ilm.visual_lm.tla_analogical_writer import (
    EgyptianWriter,
    UNKNOWN,
    flatten,
    read_words,
)
from scripts.freeze_tla_translation import MODEL, PUBLIC, ROOT, SPLITS, data, read_json
from scripts.score_tla_translation import pin

OUT = ROOT / "references/evidence/tla_all_templates"


def examine(writer, raw, frozen):
    query = read_words(raw)
    cells = flatten(
        tuple(tuple(writer.indices.get(k, UNKNOWN) for k in word) for word in query)
    )
    scores = writer.retrieval.scores(cells)
    # Stable sort preserves original training order when optical scores tie.
    order = np.argsort(-scores, kind="stable")
    reasons = Counter()
    supported = []
    for rank, index in enumerate(order, 1):
        template = writer.rows[index]
        choice, trace = writer.choose_edit(template, cells)
        reason = trace["reason"]
        reasons[reason] += 1
        if template.id == frozen["training_id"] and reason != frozen["trace"]["reason"]:
            raise ValueError("Published nearest-template decision disagrees")
        if choice is not None:
            if reason != "supported":
                raise ValueError("Unexplained placement")
            supported.append(dict(training_id=template.id, rank=rank, trace=trace))
    if sum(reasons.values()) != len(writer.rows):
        raise ValueError("Template denominator disagrees")
    return reasons, supported


def run(external):
    archive = pin(PUBLIC, external)
    writer = EgyptianWriter.load(MODEL)
    rows = []
    totals = {}
    for split, pre in SPLITS.items():
        cases = read_json(PUBLIC / (pre + "emissions.json"))["cases"]
        reasons = Counter()
        eligible = []
        with ZipFile(PUBLIC / (pre + "pixels.zip")) as bank:
            for case in cases:
                raw = bank.read(case["source"] + ".png")
                if data.H(raw) != case["source"]:
                    raise ValueError("Changed source")
                counts, choices = examine(writer, raw, case["arms"]["learned"])
                reasons.update(counts)
                if choices:
                    eligible.append(choices[0]["rank"])
                rows.append(
                    dict(
                        split=split,
                        id=case["id"],
                        source=case["source"],
                        reasons=counts,
                        supported=choices,
                    )
                )
        totals[split] = dict(
            sources=len(cases),
            templates=len(writer.rows),
            pairs=sum(reasons.values()),
            reasons=reasons,
            reachable=len(eligible),
            within_32=sum(rank <= 32 for rank in eligible),
            first_ranks=eligible,
        )
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / "coverage"
        stage.mkdir()
        ledger = stage / "coverage.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(data.dump(row) + b"\n" for row in rows), mtime=0)
        )
        result = dict(
            freeze_sha256=external,
            fit_sha256=archive["bindings"]["models/tla_analogical_writer/fit.json"],
            protocol_sha256=data.file_hash(
                ROOT / "references/tla_all_templates_protocol.md"
            ),
            script_sha256=data.file_hash(Path(__file__)),
            ledger_sha256=data.file_hash(ledger),
            splits=totals,
        )
        (stage / "result.json").write_bytes(data.dump(result) + b"\n")
        stage.rename(OUT)
    print(data.file_hash(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha256", required=True)
    run(p.parse_args().native_sha256)
