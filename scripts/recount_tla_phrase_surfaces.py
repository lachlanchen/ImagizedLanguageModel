"""Recount exact native replies directly from the two frozen PNG archives."""

from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts import assess_visual_usage as audit
from scripts.etym import (
    tla_translation_data as original,
    tla_phrase_translation_data as data,
)
from scripts.reserve_tla_phrase_assessment import (
    ARMS,
    NATIVE,
    PUB,
    RELAY,
    SPLITS,
    checked,
    require,
)

WHITE = sha256(bytes(1024)).digest()


def from_slots(words):
    cells = []
    for pos, slot in enumerate(words):
        if pos:
            cells.append(WHITE)
        cells.extend(bytes.fromhex(d) for d in slot)
    return b"".join(cells)


def from_png(raw):
    with Image.open(BytesIO(raw)) as img:
        require(
            img.format == "PNG" and img.mode == "L" and img.height == 32,
            "Non-native answer",
        )
        if img.width == 1:
            require(img.getextrema() == (255, 255), "Malformed empty sentinel")
            return b""
        ink = 255 - np.asarray(img, dtype=np.uint8)
        cells = ink.reshape(32, -1, 32).transpose(1, 0, 2)
        return b"".join(sha256(c.tobytes()).digest() for c in cells)


def recount(native_sha, relay_sha):
    data.authenticate(
        NATIVE / "freeze.json", native_sha, RELAY / "freeze.json", relay_sha
    )
    exact = audit.read(PUB / "exact.json")
    require(
        (exact["native"], exact["relay"]) == (native_sha, relay_sha),
        "Unexpected original scoring inputs",
    )
    train = {from_slots(t.target) for t in original.train()}
    from scripts.score_tla_translation import gzip_jsonl
    from scripts.review_tla_translation import zip_bytes

    private = original.ROOT / "artifacts/tla_phrase_capacity_inputs"
    target_images = {}
    exports = {}
    totals = {}
    instances = 0
    for sp, prefix in SPLITS.items():
        ledger_name = sp + ".scores.jsonl.gz"
        score = list(
            map(
                json.loads,
                gzip.decompress(
                    checked(PUB / ledger_name, exact["files"][ledger_name])
                ).splitlines(),
            )
        )
        native = audit.read(NATIVE / (prefix + "emissions.json"))["cases"]
        attached = data.references(
            sp,
            freeze_path=NATIVE / "freeze.json",
            freeze_sha256=native_sha,
            relay_path=RELAY / "freeze.json",
            relay_sha256=relay_sha,
        )
        projection = []
        sums = {m: Counter() for m in ARMS}
        cached = {}
        with ZipFile(NATIVE / (prefix + "pixels.zip")) as images:
            for row, record, ref in zip(score, native, attached, strict=True):
                require(row["id"] == ref.id == record["id"], "Wrong replayed address")
                gold = {from_slots(alt) for alt in ref.alternatives}
                require(
                    row["stored_target"] == bool(gold & train),
                    "Stored reference count mismatch",
                )
                alternatives = {}
                for entry in ref.entries:
                    words = entry["target"]
                    if words not in alternatives:
                        blob = original.render_png(entry["target_text"])
                        require(
                            from_png(blob) == from_slots(words),
                            "Incorrect German capacity input",
                        )
                        digest = sha256(blob).hexdigest()
                        target_images[digest + ".png"] = blob
                        alternatives[words] = dict(png=digest, target=words)
                require(
                    tuple(alternatives) == ref.alternatives,
                    "Wrong native alternatives or order",
                )
                projection.append(
                    dict(id=ref.id, alternatives=list(alternatives.values()))
                )
                for m in ARMS:
                    v = record["arms"][m]
                    k = v["png"]
                    if k not in cached:
                        raw = images.read(k + ".png")
                        require(sha256(raw).hexdigest() == k, "Corrupt native answer")
                        cached[k] = from_png(raw)
                    strip = cached[k]
                    correct = bool(strip and strip in gold and v["stop"] == "eos")
                    require(
                        correct == row["arms"][m]["exact"]
                        and (strip in train) == row["arms"][m]["verbatim_train"],
                        "Native exactness or stored wording mismatch",
                    )
                    sums[m].update(
                        dict(
                            exact=int(correct),
                            stored=int(strip in train),
                            new_nonempty=int(bool(strip) and strip not in train),
                        )
                    )
                    instances += 1
        for m, c in sums.items():
            require(
                all(
                    exact["splits"][sp]["arms"][m][k] == value for k, value in c.items()
                ),
                "Totals disagree",
            )
        name = sp + ".jsonl.gz"
        audit.save(private / name, gzip_jsonl(projection))
        exports[name] = audit.hashfile(private / name)
        totals[sp] = dict(
            arms=sums, distinct_answer_pngs=len(cached), sources=len(native)
        )
    report = dict(
        native=native_sha,
        relay=relay_sha,
        exact_sha256=audit.hashfile(PUB / "exact.json"),
        answer_instances=instances,
        splits=totals,
    )
    audit.save(private / "targets.zip", zip_bytes(target_images))
    exports["targets.zip"] = audit.hashfile(private / "targets.zip")
    audit.save(
        private / "receipt.json",
        audit.encode(
            dict(
                native=native_sha,
                relay=relay_sha,
                exact=report["exact_sha256"],
                files=exports,
            )
        ),
    )
    report["capacity_projection_sha256"] = audit.hashfile(private / "receipt.json")
    audit.save(PUB / "surface_recount.json", audit.encode(report))
    print(audit.hashfile(PUB / "surface_recount.json"))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "relay"):
        p.add_argument("--" + k + "-sha256", required=True)
    args = p.parse_args()
    recount(args.native_sha256, args.relay_sha256)
