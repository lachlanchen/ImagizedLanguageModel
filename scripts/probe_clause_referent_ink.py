"""Replace one uniquely occurring bound source word with actual oracle ink."""
from collections import Counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from ilm.visual_lm.clause_split import ClauseSplitter
from scripts.evaluate_visual_clause_split import (
    EVIDENCE, MODEL, ROOT, WORK, as_png, check, digest, file_hash, grouped_picture,
    groups_from_png, load, raster, write_json,
)
from scripts.fit_grounded_optical_rewrite import Pictures


def oracle_word(path):
    entries = pq.read_table(path, filters=[("char", "=", "言")]).to_pylist()
    unique = {}
    for entry in sorted(entries, key=lambda e: e["glyph_id"]):
        bitmap = entry["bits"]
        unique.setdefault(bitmap, entry["glyph_id"])
        if len(unique) == 2:
            break
    if len(unique) != 2:
        raise ValueError("Two distinct oracle forms are required")
    pixels = []
    for raw in unique:
        mask = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(32, 2, 32, 2)
        tile = ((255 * mask.sum(axis=(1, 3)) + 2) // 4).astype(np.uint8)
        pixels.append(tile.tobytes())
    return b"".join(pixels), list(unique.values())


def main():
    receipt = EVIDENCE / "historical_ink.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    source_table = ROOT / "datasets/ilm_etym/glyphs/evobc_oracle.parquet"
    token, glyphs = oracle_word(source_table)
    inputs = load(WORK / "inputs.json")
    ledger = load(WORK / "ledger.json")
    freeze = load(WORK / "prediction_freeze.json")
    for name in ("ledger.json", "emissions.zip"):
        check(WORK / name, freeze["files"][name])
    models = {name: ClauseSplitter(MODEL, name) for name in ("literal", "referent")}
    if any(token in m.ink.values() for m in models.values()):
        raise ValueError("Oracle word is a trained literal")
    eligible = bound = 0
    records = []
    with TemporaryDirectory(dir=WORK) as tmp:
        from pathlib import Path
        archive = Path(tmp) / "historical_ink.zip"
        with ZipFile(archive, "w") as dest, ZipFile(WORK / "inputs.zip") as given, ZipFile(WORK / "emissions.zip") as emitted:
            outputs = Pictures(dest)
            for row, original in zip(inputs, ledger, strict=True):
                assert row["case"] == original["case"]
                case = row["case"]
                src = given.read(row["member"])
                assert digest(src) == row["png"] == original["source_png"]
                words, = groups_from_png(src)
                if token in words:
                    raise ValueError("Oracle word collides with original input")
                span = original["arms"]["referent"]["metadata"].get("copy_span")
                if span is None:
                    continue
                bound += 1
                counts = Counter(words)
                at = next((i for i in range(*span) if counts[words[i]] == 1), None)
                if at is None:
                    continue
                eligible += 1
                if len(records) >= 16:
                    continue
                altered = words[:at] + [token] + words[at + 1:]
                blob = as_png(grouped_picture([altered]))
                assert groups_from_png(blob) == [altered]
                outputs.put(f"{case}/source.png", blob)
                arms = {}
                for arm, model in models.items():
                    prior = original["arms"][arm]
                    original_blob = emitted.read(prior["member"])
                    assert digest(original_blob) == prior["png"]
                    expected = [[token if w == words[at] else w for w in group]
                                for group in groups_from_png(original_blob)]
                    groups, actual = model.answer(raster(blob))
                    png = as_png(grouped_picture(groups))
                    assert groups_from_png(png) == groups
                    outputs.put(f"{case}/{arm}.png", png)
                    same = all(prior["metadata"].get(k) == actual.get(k) for k in
                               ("operation", "splice", "consumed", "copy_span", "copy_target"))
                    copies = sum(g.count(token) for g in groups)
                    if arm == "literal" and copies > 1:
                        raise AssertionError("New bitmap independently duplicated by literal arm")
                    arms[arm] = dict(stable=same, exact=groups == expected, copies=copies, png=digest(png))
                records.append(dict(case=case, index=at, old_word=digest(words[at]), source=digest(blob), arms=arms))
        archive_hash = None
        if records:
            archive_hash = file_hash(archive)
            archive.replace(WORK / archive.name)
        write_json(receipt, dict(protocol=file_hash(ROOT / "references/visual_clause_referent_ink_protocol.md"),
                   cohort=len(inputs), bound=bound, eligible=eligible, tested=len(records),
                   source_table=file_hash(source_table), ids=glyphs, new_word=digest(token),
                   weight_hash=file_hash(MODEL / "operations.zip"), ledger=file_hash(WORK / "ledger.json"),
                   archive=archive_hash, cases=records))


if __name__ == "__main__":
    main()
