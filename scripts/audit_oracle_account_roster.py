"""Independent pre-fit check of OBIMD geometry, membership and complete strips."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

ROOT = Path("references/evidence/oracle_account_data")
BANK = Path("artifacts/oracle_account_data")
EDITION = Path("artifacts/oracle_semantic_sources/data.json")
OUT = Path("references/evidence/oracle_account_assessment")
VIEWS = ("facsimile", "rubbing")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hashfile(path):
    with path.open("rb") as f:
        state = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            state.update(block)
        return state.hexdigest()


def assigned(piece):
    if re.fullmatch("HD[0-9]+", piece):
        return "huadong"
    assert re.fullmatch("H[0-9]+", piece)
    value = int.from_bytes(hashlib.sha256(("oracle-account-reader-v1|" + piece).encode()).digest()[:4], "big")
    return "heji" if value % 10 == 0 else "fit"


def imagehash(arr):
    out = io.BytesIO()
    Image.fromarray(arr).save(out, format="PNG", compress_level=1)
    return sha(out.getvalue())


def verify(external):
    receipt = ROOT / "preparation.json"
    assert hashfile(receipt) == external
    prep = json.loads(receipt.read_bytes())
    for path, pin in prep["bindings"].items():
        assert hashfile(Path(path)) == pin, path
    for name, pin in prep["files"].items():
        assert hashfile(ROOT / name) == pin
    banks = {}
    for view in VIEWS:
        file = BANK / (view + ".npy")
        assert hashfile(file) == prep["physical"][view]
        banks[view] = np.load(file, mmap_mode="r", allow_pickle=False)
    groups = []
    cursor = 0
    no_picture = 0
    for record in json.loads(EDITION.read_bytes()):
        piece = record["RubbingName"]
        for gi, group in enumerate(record["RecordUtilSentenceGroupVoList"] or []):
            if not re.fullmatch("InscriptionSentence[0-9]*", group["GroupCategory"]):
                continue
            indices = sorted(c.get("OrderNumber", 0) for c in (group["RecordUtilOracleCharVoList"] or []))
            if not indices:
                continue
            row = dict(id=f"{piece}/{gi}", piece=piece, group=gi, start=cursor, split=assigned(piece))
            row["cells"] = [{"order": order} for order in indices]
            hashes = {}
            for view, bank in banks.items():
                tiles = bank[cursor:cursor + len(indices)]
                for cell, tile in zip(row["cells"], tiles, strict=True):
                    cell[view] = sha(tile.tobytes()) if tile.min() != tile.max() else None
                hashes[view] = imagehash(tiles.transpose(1, 0, 2).reshape(64, -1))
            row["sources"] = hashes
            cursor += len(indices)
            if any(c[v] is not None for c in row["cells"] for v in VIEWS):
                groups.append(row)
            else:
                no_picture += 1
    assert all(len(bank) == cursor for bank in banks.values())
    held = {v:{r["sources"][v] for r in groups if r["split"] != "fit" and any(c[v] for c in r["cells"])} for v in VIEWS}
    admitted = defaultdict(list)
    duplicate = 0
    for r in groups:
        if r["split"] == "fit" and any(any(c[v] for c in r["cells"]) and r["sources"][v] in held[v] for v in VIEWS):
            duplicate += 1
        else:
            admitted[r["split"]].append(r)
    counts = {}
    for split in ("fit", "heji", "huadong"):
        name = "fit.jsonl.gz" if split == "fit" else split + ".sources.jsonl.gz"
        with gzip.open(ROOT / name, "rt") as file:
            for record, expected in zip(map(json.loads, file), admitted[split], strict=True):
                if split == "fit":
                    assert len(record.pop("labels")) == len(record["cells"])
                assert record == expected, expected["id"]
        rows = admitted[split]
        counts[split] = dict(pieces=len({r["piece"] for r in rows}), groups=len(rows),
                             cells=sum(len(r["cells"]) for r in rows),
                             visible={v:sum(bool(c[v]) for r in rows for c in r["cells"]) for v in VIEWS})
    assert counts == prep["counts"]
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(data_sha256=external, counts=counts, publisher_positions=cursor,
                  excluded_no_picture=no_picture, excluded_fit_equal_held_strip=duplicate,
                  code_sha256=hashfile(Path(__file__)), roster_files=prep["files"],
                  scope="Publisher piece, group, order and occurrence count; independently hashed both native banks, every stored cell and full strip. Edition labels unused.")
    (OUT / "roster.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha256")
    verify(parser.parse_args().sha256)
