"""Recheck original head photographs, masked quoted bytes and FIT glyph identities."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import gzip
import json

from PIL import Image

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_usage_data as data
from scripts.etym import qualify_shuowen_usage as qual
from scripts.etym import shuowen_codh_source as codh


def main():
    rec = data._receipt()
    for name, pin in rec["files"].items():
        codh.checked_file(data.PUBLIC / name, pin)
    chars = json.loads((data.PUBLIC / "glyphs.json").read_bytes())
    reversals = {v["key"]: k for k, v in chars.items()}
    assert len(chars) == len(reversals) and data.MASK_KEY not in reversals
    raw = gzip.decompress((data.PUBLIC / "tiles.bin.gz").read_bytes())
    order = sorted(reversals)
    assert len(raw) == 1024 * len(order)
    palette = {k: raw[i * 1024 : (i + 1) * 1024] for i, k in enumerate(order)}
    fit = Ink.load(
        expected_sha256=rec["bindings"]["models/seal_gloss_ink/manifest.json"]
    )
    shared = 0
    for k, tile in palette.items():
        assert k == codh.digest(tile)
        char = reversals[k]
        if char in fit.keys:
            assert fit.keys[char] == k and tile == fit.palette[k]
            shared += 1
    original = {row["id"]: row for row in codh.sources()}
    addressed = qual.OUT / "addresses.jsonl.gz"
    codh.checked_file(addressed, rec["bindings"][str(addressed)])
    first = {s: {} for s in data.COUNTS}
    with gzip.open(addressed) as f:
        for line in f:
            r = json.loads(line)
            if r["split"] in first:
                first[r["split"]].setdefault(r["group"], r)
    counts = Counter()
    body_keys = Counter()
    for s in data.COUNTS:
        rows = data.train() if s == "fit" else data.inputs(s)
        for row, w in zip(rows, first[s].values(), strict=True):
            assert (
                row["id"] == w["id"]
                and row["group"] == w["group"]
                and row["status"] == "available"
            )
            assert (
                codh.digest(row["jpeg"])
                == w["source_sha256"]
                == original[row["id"]]["jpeg_sha256"]
            )
            assert (s == "fit") == ("gloss" in row)
            assert (s == "fit") == ("radical" in row)
            out = []
            with Image.open(BytesIO(row["context_png"])) as im:
                assert not im.info and im.height == 32 and im.mode == "L"
                for i in range(im.width // 32):
                    key = sha256(
                        bytes(
                            255 - x
                            for x in im.crop((32 * i, 0, 32 * i + 32, 32)).tobytes()
                        )
                    ).hexdigest()
                    out.append(
                        original[row["id"]]["head"]
                        if key == data.MASK_KEY
                        else reversals[key]
                    )
                    if key == data.MASK_KEY:
                        assert i == w["head_offset"] - w["start"]
            assert codh.digest("".join(out).encode()) == w["quote_sha256"]
            assert len(out) == w["end"] - w["start"]
            counts[s] += 1
            body_keys[s] += len(out)
    assert (
        dict(counts) == data.COUNTS and shared == rec["shared_with_fit_target_painter"]
    )
    print(
        json.dumps(
            dict(
                rows=counts,
                cells=body_keys,
                shared_source_target_characters=shared,
                source_sha256=data.PREPARATION_SHA,
            )
        )
    )


if __name__ == "__main__":
    main()
