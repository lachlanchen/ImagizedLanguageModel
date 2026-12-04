"""Recount admitted OBIMD masks and compare archived visible pixels to addressed facsimiles."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image
import pyarrow.parquet as pq

from scripts.etym import obimd_gap_data as data

PREPARATION = "60e98f256138a52949c900bf17e2bb1c65cc4a1468e086cfd3b47d118c4bcd25"
ABSENT = {"", "?", "？", "□", "〓", "�", "未識", "未知", "unknown", "null", "n/a"}


def ranked(*fields):
    wire = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(wire).digest()


def native_index(path):
    index = defaultdict(dict)
    columns = [
        "glyph_id",
        "piece",
        "group",
        "order",
        "group_kind",
        "label",
        "char",
        "bits",
    ]
    row_number = 0
    for batch in pq.ParquetFile(path).iter_batches(
        columns=columns, use_threads=False, batch_size=1024
    ):
        for record in batch.to_pylist():
            gid = record["glyph_id"]
            assert gid == f"obimd:{record['piece']}:{record['group']}:{record['order']}"
            key = tuple(
                record[name] for name in ("piece", "group_kind", "label", "char")
            )
            bits = record["bits"]
            assert len(bits) == 512
            index[gid].setdefault(key, {}).setdefault(bits, row_number)
            row_number += 1
    return index, row_number


def lookup(index, piece, kind, sign):
    matches = index.get(sign["glyph_id"], {}).get(
        (piece, kind, sign["label"], sign["char"]), {}
    )
    if len(matches) == 1:
        bits, row = next(iter(matches.items()))
        if any(bits):
            return bits, row
    return None, None


def check_png(raw, cells, k):
    with Image.open(BytesIO(raw)) as strip:
        assert (
            strip.format == "PNG"
            and strip.mode == "L"
            and strip.size == (64 * len(cells), 64)
        )
        for i, (bits, _) in enumerate(cells):
            crop = strip.crop((64 * i, 0, 64 * (i + 1), 64))
            if k <= i <= k + 1:
                assert crop.getextrema() == (127, 127)
            elif bits is None:
                assert crop.getextrema() == (255, 255)
            else:
                # PIL's 1-bit raw decoder puts the leftmost packed bit first.
                bitmap = Image.frombytes("1", (64, 64), bits)
                expected = bitmap.convert("L").point(lambda p: 255 - p)
                assert crop.tobytes() == expected.tobytes()


def recount():
    assert data.file_hash(data.RECEIPT) == PREPARATION
    info = data.receipt()
    for name, expected in info["originals"].items():
        assert data.file_hash(data.ROOT / name) == expected
    corpus = data.ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz"
    glyphpath = data.ROOT / "datasets/ilm_etym/glyphs/obimd_oracle.parquet"
    index, nrows = native_index(glyphpath)
    catalog = data.exemplar_catalog()
    pictured, hidden = Counter(), Counter()
    first = {}
    addresses = {}
    cases = Counter()
    counts = defaultdict(Counter)
    with ExitStack() as stack:
        archives = {}
        for split in data.SPLITS:
            roster = data.checked(data.PUBLIC, split + ".sources.jsonl.gz", info)
            archives[split] = stack.enter_context(
                ZipFile(data.checked(data.PUBLIC, split + ".sources.zip", info))
            )
            for r in data.rows(roster):
                addr = r["line"], r["group"]
                assert addr not in addresses
                addresses[addr] = split, r

        for line, piece_row in enumerate(data.rows(corpus)):
            piece = piece_row["piece"]
            for group, g in enumerate(piece_row["groups"]):
                signs, kind = g["signs"], g["kind"]
                if not (
                    piece
                    and re.fullmatch(r"InscriptionSentence[0-9]*", kind or "")
                    and len(signs) >= 6
                ):
                    continue
                cells = [lookup(index, piece, kind, sign) for sign in signs]
                labels = [sign["label"] for sign in signs]
                labelled = [
                    isinstance(v, str) and v.strip().casefold() not in ABSENT
                    for v in labels
                ]
                eligible = []
                for i in range(len(signs) - 3):
                    if all(bits is not None for bits, _ in cells[i : i + 4]) and all(
                        labelled[i + 1 : i + 3]
                    ):
                        eligible.append(i + 1)
                if not eligible:
                    continue
                split, row = addresses.pop((line, group))
                k = min(
                    eligible,
                    key=lambda i: (
                        ranked("obimd-gap-mask-v1", piece, line, group, i),
                        i,
                    ),
                )
                assert (row["piece"], row["positions"], row["mask_start"]) == (
                    piece,
                    len(signs),
                    k,
                )
                assert (
                    row["id"]
                    == "og-" + ranked("obimd-gap-id-v1", piece, line, group).hex()
                )
                assert row["cells"] == [
                    sha256(b).hexdigest()
                    if b is not None and j not in (k, k + 1)
                    else None
                    for j, (b, _) in enumerate(cells)
                ]
                raw = archives[split].read(row["member"])
                assert sha256(raw).hexdigest() == row["png_sha256"]
                check_png(raw, cells, k)
                cases[split] += 1
                totals = counts[split]
                totals["positions"] += len(signs)
                totals["eligible_windows"] += len(eligible)
                totals["holes"] += 2
                totals["visible_pictured"] += sum(b is not None for b, _ in cells) - 2
                totals["missing_images"] += sum(b is None for b, _ in cells)
                if split == "train":
                    hidden.update(labels[k : k + 2])
                    for j, (b, raw_row) in enumerate(cells):
                        if b is None or not labelled[j]:
                            continue
                        label = labels[j]
                        pictured[label] += 1
                        addr = piece.encode(), line, group, j
                        if label not in first or addr < first[label][0]:
                            first[label] = addr, b, signs[j], raw_row
    assert not addresses, "Published cases absent from independent eligibility census"
    assert set(first) == set(catalog)
    for sign_id, (addr, b, sign, raw_row) in first.items():
        rec = catalog[sign_id]
        assert (
            rec["piece"].encode(),
            rec["line"],
            rec["group"],
            rec["position"],
        ) == addr
        assert (
            rec["bits_sha256"],
            rec["glyph_id"],
            rec["reading"],
            rec["parquet_row"],
            rec["occurrences"],
        ) == (
            sha256(b).hexdigest(),
            sign["glyph_id"],
            sign["char"],
            raw_row,
            pictured[sign_id],
        )
    for split, n in cases.items():
        t = info["splits"][split]
        assert (
            n == t["groups"]
            and counts[split]["eligible_windows"] == t["eligible_windows"]
        )
        assert counts[split]["missing_images"] == t["unknowns"]["missing_image"]

    def top_five(count):
        return [
            {"label": key, "reading": catalog[key]["reading"], "occurrences": n}
            for key, n in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        ]

    return dict(
        preparation_sha256=PREPARATION,
        originals=info["originals"],
        recount_script_sha256=data.file_hash(Path(__file__)),
        parquet_rows=nrows,
        groups=dict(cases),
        checked=counts,
        exemplar_addresses=len(first),
        labelled_pictured_train_positions=pictured.total(),
        most_frequent_train_labels=top_five(pictured),
        labelled_train_mask_positions=hidden.total(),
        most_frequent_train_hidden_labels=top_five(hidden),
    )


if __name__ == "__main__":
    receipt = data.PUBLIC / "recount.json"
    payload = (json.dumps(recount(), ensure_ascii=False, indent=2) + "\n").encode()
    if receipt.exists() and receipt.read_bytes() != payload:
        raise ValueError("Previous recount differs")
    receipt.write_bytes(payload)
    print(sha256(payload).hexdigest())
