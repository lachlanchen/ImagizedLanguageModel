"""Rebuild emitted lexical strips from original cells and independently recount edit support."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from io import BytesIO
import json
from os.path import commonprefix
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data
from scripts.freeze_derivative_heads import ARMS, DESTINATION, OLD, document


OUT = DESTINATION.with_name("derivative_head_replay")


def learn_evidence(rows):
    global_support, local_support = defaultdict(set), defaultdict(set)
    for row in rows:
        head, base, affix = (row[k] for k in ("head", "base", "affix"))
        if affix.endswith("-"):
            head, base = head[::-1], base[::-1]
        keep = len(commonprefix((head, base)))
        removed, added = head[keep:], base[keep:]
        if keep < 2 or len(removed) > 12 or len(added) > 8 or head == base:
            continue
        rule = (removed, added, affix)
        global_support[rule].add(row["group"])
        for begin in range(max(0, len(head) - 8), len(head) + 1):
            local_support[rule, head[begin:]].add(row["group"])
    return global_support, local_support


def cells(png, row, width=ink.WIDTH, height=ink.HEIGHT):
    with Image.open(BytesIO(png)) as im:
        strip = np.array(im.convert("L").crop((0, row * height, im.width, (row + 1) * height)))
    tiles = [strip[:, x : x + width].tobytes() for x in range(0, strip.shape[1], width)]
    blank = bytes([255]) * (height * width)
    while tiles and tiles[-1] == blank:
        tiles.pop()
    return tiles


def png_bytes(tiles, width, height):
    array = np.frombuffer(b"".join(tiles), np.uint8).reshape(-1, height, width)
    out = BytesIO()
    Image.fromarray(array.transpose(1, 0, 2).reshape(height, -1)).save(out, format="PNG", compress_level=4)
    return out.getvalue()


def joint_reply(head, decision, fit_row, fit_tiles, support):
    trace = decision["rule"]
    affix = fit_row["affix"]
    reverse = affix.endswith("-")
    expected_side = "prefix" if reverse else "suffix"
    data.check(trace["affix"] == affix and trace["orientation"] == expected_side, "Detached affix")
    a, b, signed_affix = fit_tiles
    if reverse:
        a, b, head = a[::-1], b[::-1], head[::-1]
    prefix = commonprefix((a, b))
    removed, added = a[len(prefix):], b[len(prefix):]
    expected_removed = trace["remove"]
    expected_added = trace["add"]
    rule = (expected_removed, expected_added, affix)
    data.check(removed == cells(ink.answer(expected_removed), 0), "Wrong witnessed deletion")
    data.check(added == cells(ink.answer(expected_added), 0), "Wrong witnessed addition")
    n = len(head) - len(removed)
    data.check(n >= 2 and head[n:] == removed, "Edit does not apply to head")
    k = trace["key_length"]
    data.check(len(trace["key"]) == k and head[len(head)-k:] == cells(ink.answer(trace["key"]), 0),
               "Wrong conditioning context")
    global_counts, local_counts = support
    data.check(len(global_counts[rule]) == trace["global_family_support"]
               and len(local_counts[rule, trace["key"]]) == trace["family_support"]
               and fit_row["group"] in local_counts[rule, trace["key"]], "Incorrect family support")
    data.check(a[len(a)-k:] == head[len(head)-k:], "Witness has another context")
    base = head[:n] + added
    if reverse:
        base.reverse()
    actual = {name: png_bytes(values, ink.WIDTH, ink.HEIGHT)
              for name, values in (("base", base), ("affix", signed_affix))}
    for name, png in actual.items():
        data.check(png == ink.answer(decision[name]), "Replayed image disagrees with lexical output")
    return actual


def main(pin):
    release = data.read(DESTINATION / "freeze.json", pin)
    for name, expected in release["files"].items():
        data.check(data.sha(DESTINATION / name) == expected, "Changed emission release")
    rows = {r["id"]: r for r in data.train()}
    support = learn_evidence(rows.values())

    @lru_cache(maxsize=1024)
    def witness_tiles(wid):
        row = rows[wid]
        page = ink.source(*(row[k] for k in ink.FIELDS))
        data.check(data.digest(page) == row["source"], "Changed FIT page")
        return [cells(page, i) for i in range(3)]

    weights = OLD / "weights.json.gz"
    data.check(data.sha(weights) == release["bindings"][str(weights.relative_to(data.ROOT))], "Changed old model")
    vocabulary = json.loads(gzip.decompress(weights.read_bytes()))["glyphs"]
    native_atlas = data.ROOT / "models/derivative_head_reader/ascii32.ink.gz"
    native = gzip.decompress(native_atlas.read_bytes())
    symbols = {bytes.fromhex(h) for h in vocabulary}
    symbols.update(native[i:i+1024] for i in range(0, len(native), 1024))
    old_tiles = {data.digest(b): (255 - np.frombuffer(b, np.uint8)).tobytes() for b in symbols}
    data.check(len(old_tiles) == len(symbols), "Old optical tile collision")

    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp)
        seen, ledger, counts = set(), [], Counter()
        with ZipFile(DESTINATION / "heads.zip") as heads, ZipFile(stage / "images.zip", "w") as images:
            def store(payload):
                key = data.digest(payload)
                if key not in seen:
                    images.writestr(key + ".png", payload)
                    seen.add(key)
                return key

            for split in data.SPLITS:
                name = split + ".emissions.jsonl.gz"
                for row in data.records(DESTINATION / name, release["files"][name]):
                    source = heads.read(row["head_png"] + ".png")
                    data.check(data.digest(source) == row["head_png"], "Changed native head")
                    original = cells(source, 0)
                    out = dict(id=row["id"], split=split, head_png=row["head_png"], arms={})
                    for arm in ARMS:
                        decision = row["arms"][arm]
                        if arm in ("program", "nearest"):
                            result = {}
                            for rel, hashes in decision.get("raw_ink", {}).items():
                                payload = png_bytes([old_tiles[h] for h in hashes], 32, 32)
                                result[rel] = payload
                            data.check(len(result) == 3 or decision.get("reason") == "over_32_cells",
                                       "Missing optical relation")
                        elif decision["status"] == "ok":
                            w = decision["witness"]
                            fit_row = rows[w["id"]]
                            data.check(all(fit_row[k] == w[k] for k in ("group", "source")), "Wrong FIT witness")
                            result = joint_reply(original, decision, fit_row, witness_tiles(w["id"]), support)
                        else:
                            data.check(decision["status"] == "abstain" and decision["rule"] is None,
                                       "Missing selected rule")
                            result = {}
                        out["arms"][arm] = {rel: store(payload) for rel, payload in result.items()}
                        counts[arm + "_strips"] += len(result)
                    ledger.append(out)
        (stage / "rows.jsonl.gz").write_bytes(gzip.compress(b"".join(map(document, ledger)), mtime=0))
        receipt = dict(release_sha256=pin, rows=len(ledger), images=len(seen), counts=counts,
                       evidence="Older images use returned 32px glyph digests. Joint/literal images reuse recipient and authenticated FIT witness cells.",
                       files={p.name: data.sha(p) for p in stage.iterdir()},
                       script_sha256=data.sha(Path(__file__)))
        (stage / "result.json").write_bytes(document(receipt))
        stage.rename(OUT)
    print(data.sha(OUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha", required=True)
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit("Original head replay exists")
    main(args.freeze_sha)
