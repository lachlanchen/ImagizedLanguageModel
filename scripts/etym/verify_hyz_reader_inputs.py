"""Replay original HD sign boxes into the public Huadong reader's two native views."""

from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.etym import hyz_accounts as data, oracle_account_data as reader
from scripts.etym import qualify_oracle_meanings as old
from scripts.etym.build_glyphs import bits_of
from scripts.etym.prepare_hyz_accounts import dump, photo_archive, rows

PIN = "0d4f240942e14e6300f05533b2ee9b64ba9eeb669a3080b48d82d28d2a280f58"


def run():
    data.require(
        reader.hash_file(data.PUBLIC / "preparation.json") == PIN,
        "Changed account release",
    )
    optical = {r["id"]: r for r in reader.roster("huadong")}
    lines = [
        ("extended", r["account"], r["reader_id"], r["source"]) for r in data.cases()
    ]
    lines += [
        (
            "prior_strict",
            r["account"],
            f"{r['id']}/{r['group_index']}",
            r["source_images"],
        )
        for r in rows(old.PUBLIC / "strict_lines.jsonl.gz")
    ]
    counts = {}
    ledger = []
    with ExitStack() as stack:
        archives = {
            view: stack.enter_context(photo_archive(view)) for view in reader.VIEWS
        }
        for tier, account, reader_id, source in lines:
            row = optical[reader_id]
            jpeg = {}
            native = {}
            for view in reader.VIEWS:
                address = source[view]
                raw = archives[view].read(address["member"])
                data.require(
                    data.digest(raw) == address["member_sha256"],
                    "Original image mismatch",
                )
                jpeg[view] = data.digest(raw)
                full = Image.open(BytesIO(raw)).convert("L")
                packed_strip = reader.strip(row, view)
                data.require(
                    data.digest(packed_strip) == row["sources"][view],
                    "Native strip mismatch",
                )
                picture = Image.open(BytesIO(packed_strip)).convert("L")
                data.require(
                    picture.size == (64 * len(row["cells"]), 64), "Wrong strip width"
                )
                for i, (c, s) in enumerate(
                    zip(row["cells"], address["crops"], strict=True)
                ):
                    data.require(c["order"] == s["order"], "Wrong sign order")
                    x, y, w, h = s["xywh"]
                    crop = full.crop((x, y, x + w, y + h))
                    data.require(
                        data.digest(crop.tobytes()) == s["gray_sha256"],
                        "Changed original region",
                    )
                    if view == "facsimile":
                        bits = bits_of(crop)
                        if "native64_sha256" in s:
                            data.require(
                                data.digest(bits) == s["native64_sha256"],
                                "Packed bit mismatch",
                            )
                        cell = 255 * (
                            1 - np.unpackbits(np.frombuffer(bits, dtype=np.uint8))
                        ).reshape(64, 64)
                    else:
                        cell = reader.rubbing_cell(full, ",".join(map(str, s["xywh"])))
                    data.require(
                        cell is not None
                        and data.digest(cell.tobytes()) == c[view]
                        and cell.tobytes()
                        == picture.crop((64 * i, 0, 64 * i + 64, 64)).tobytes(),
                        "Wrong source cell",
                    )
                native[view] = data.digest(packed_strip)
            ledger.append(
                dict(
                    tier=tier,
                    account=account,
                    reader_id=reader_id,
                    positions=len(row["cells"]),
                    jpeg_sha256=jpeg,
                    reader_png_sha256=native,
                )
            )
    for tier in ("extended", "prior_strict"):
        cohort = [r for r in ledger if r["tier"] == tier]
        counts[tier] = dict(
            lines=len(cohort),
            pieces=len({r["reader_id"].split("/")[0] for r in cohort}),
            positions=sum(r["positions"] for r in cohort),
        )
    out = data.PUBLIC / "reader.inputs.jsonl.gz"
    dump(out, ledger)
    receipt = dict(
        data_sha256=PIN,
        prior_strict_sha256=reader.hash_file(old.PUBLIC / "strict_lines.jsonl.gz"),
        reader_preparation_sha256=reader.hash_file(reader.PUBLIC / "preparation.json"),
        verifier_sha256=reader.hash_file(Path(__file__)),
        roster_sha256=reader.hash_file(reader.PUBLIC / "huadong.sources.jsonl.gz"),
        ledger_sha256=reader.hash_file(out),
        tiers=counts,
        distinct_pieces=len({r["reader_id"].split("/")[0] for r in ledger}),
    )
    (data.PUBLIC / "reader_replay.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(counts, receipt["distinct_pieces"])


if __name__ == "__main__":
    run()
