"""Independently read the training page rasters and apply frozen edit addresses in reverse."""

from collections import Counter
import gzip
import json
import os
from hashlib import sha256
from pathlib import Path

from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.standalone_page import ORDER, unpack
from scripts.etym import prepare_verified_decontext as bank
from scripts.natural_reason_data import runs
from scripts.train_standalone_sentence import source_page


def image_sequence_sha256(words):
    h = sha256()
    for w in words:
        h.update(len(w).to_bytes(8, "big"))
        h.update(w)
    return h.hexdigest()


def verify():
    root = bank.data.ROOT / "references/evidence/standalone_copy_span_ceiling"
    result = bank.data.read(root / "result.json")
    ledger = root / "witnesses.jsonl.gz"
    bank.data.require(
        bank.data.sha(ledger) == result["witness_file_sha256"], "Wrong census ledger"
    )
    counts = Counter()
    with gzip.open(ledger) as f:
        for r, record in zip(bank.samples("train"), map(json.loads, f), strict=True):
            bank.data.require(r["id"] == record["id"], "Wrong case")
            page, palette = unpack(source_page(r))
            fields = {k: tuple(palette[key] for key in getattr(page, k)) for k in ORDER}
            (target,) = r["targets"]
            target_words = tuple(
                w for line in read_runs(picture(runs(target))) for w in line
            )
            bank.data.require(
                record["target_ink_sha256"] == image_sequence_sha256(target_words),
                "Wrong target raster",
            )
            bank.data.require(
                record["field_ink_sha256"]
                == {k: image_sequence_sha256(v) for k, v in fields.items()},
                "Wrong source raster",
            )
            available = set().union(*fields.values())
            absent = [i for i, w in enumerate(target_words) if w not in available]
            bank.data.require(
                absent == [v["index"] for v in record["missing"]],
                "Wrong missing surfaces",
            )
            counts["sources_read_from_rasters"] += 1
            for key in ("min_edits", "min_copies"):
                plan = record[key]
                if plan is None:
                    bank.data.require(bool(absent), "No plan for writable sequence")
                    continue
                actual = list(fields["sentence"])
                upper = len(actual)
                for edit in reversed(plan["edits"]):
                    a, b = edit["remove"]
                    bank.data.require(0 <= a <= b <= upper, "Invalid reverse edit")
                    piece = ()
                    if edit["copy"] is not None:
                        field, lo, hi = edit["copy"]
                        bank.data.require(
                            0 <= lo < hi <= len(fields[field]), "Invalid source witness"
                        )
                        piece = fields[field][lo:hi]
                    else:
                        bank.data.require(a < b, "Empty action")
                    actual[a:b] = piece
                    upper = a
                bank.data.require(
                    tuple(actual) == target_words, "Reverse replay differs"
                )
                counts["plans_reconstructed"] += 1
            counts["target_words_read_from_rasters"] += len(target_words)
    receipt = dict(
        counts=counts,
        bank_sha256=result["bank_sha256"],
        witnesses_sha256=bank.data.sha(ledger),
        verifier_sha256=bank.data.sha(Path(__file__)),
    )
    bank.publish(
        root / "raster_replay.json",
        (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode(),
    )
    print(dict(counts))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    verify()
