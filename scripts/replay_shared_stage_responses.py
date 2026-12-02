"""Measure a complete warmed CPU response and verify the regenerated output pixels."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.modifier_reader import ModifierReader
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.author_shared_stage_requests import OUT, WORK
from scripts.author_pictured_modifiers import WORK as PREVIOUS_WORK, OUT as PREVIOUS
from scripts.evaluate_page_inventory import png
from scripts.train_page_inventory import KEYS, MODEL as WRITER, pixels, sha, write_json
from scripts.train_pictured_modifiers import MODEL as ORDERED
from scripts.train_shared_stage_reader import DEST
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load


def read(path):
    return json.loads(path.read_text())


def main():
    report = OUT / "latency.json"
    if report.exists():
        raise FileExistsError(report)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    table = read(OUT / "panel.json")
    gold = {text: key for obj in table["pairs"] for key, text in obj["members"]}
    gold.update({obj["question"]: "full" for obj in table["histories"]})
    assert len(gold) == 80
    scores = read(OUT / "predictions.json")["scores"]
    routes = PicturedCues(WRITER / "pictured_cues.npz")
    calibration = read(WRITER / "inventory-cues.json")
    assert calibration["bank"] == sha(WRITER / "pictured_cues.npz") and calibration[
        "weights"
    ] == sha(WRITER / "inventory.safetensors")
    cues = routes.select(calibration["indices"])
    writer = load(WRITER / "inventory.safetensors")
    paths = {
        "ordered": ORDERED / "ordered.npz",
        "canonical-stage": DEST / "canonical-stage.npz",
        "shared-stage": DEST / "shared-stage.npz",
    }
    readers = {
        "fragment": routes,
        **{k: ModifierReader.load(v) for k, v in paths.items()},
    }
    cases = read(PREVIOUS / "pages.json")
    archive = PREVIOUS_WORK / "emissions.zip"
    assert read(PREVIOUS / "result.json")["physical_archive"] == sha(archive)
    with ZipFile(archive) as z:
        for case in cases:
            if case["cohort"] != "fresh" or case["version"] != "original":
                continue
            _, keys, values = read_page(BytesIO(z.read(case["page"])))
            if all(
                any(np.array_equal(pixels(label), key) for key in keys)
                for label in KEYS[:3]
            ):
                break
        else:
            raise ValueError("Could not find the registered three-stage page")
        expected = [z.read(f) if f else b"" for f in case["emitted"]]
    job = [(name, q) for name in readers for q in gold]
    job.sort(
        key=lambda item: sha256(json.dumps(item, ensure_ascii=False).encode()).digest()
    )
    timings = {}
    stored = set()
    archive_path = WORK / "direct-responses.zip"
    with torch.inference_mode(), ZipFile(archive_path, "w", ZIP_DEFLATED) as dest:
        for reader in readers.values():
            idx, _ = reader.locate(pixels("Show the forms in historical order."))
            writer.write(cues[idx], keys, values)
        for name, q in job:
            image = pixels(q)
            t0 = perf_counter_ns()
            idx, _ = readers[name].locate(image)
            t1 = perf_counter_ns()
            y, trace = writer.write(cues[idx], keys, values)
            t2 = perf_counter_ns()
            assert (
                idx == scores[q][name][0] and (trace[-1] == 0) == case["stopped"][idx]
            )
            data = png(strip(y)) if len(y) else b""
            assert data == expected[idx]
            key = sha256(data).hexdigest() + ".png" if data else ""
            if key and key not in stored:
                dest.writestr(key, data)
                stored.add(key)
            timings.setdefault(name, []).append(
                dict(
                    question=q,
                    operation=idx,
                    png=key,
                    stopped=trace[-1] == 0,
                    cells=len(y),
                    reader_ms=(t1 - t0) / 1e6,
                    writer_ms=(t2 - t1) / 1e6,
                    total_ms=(t2 - t0) / 1e6,
                )
            )
    aggregates = {}
    base_bytes = sum(
        (WRITER / f).stat().st_size
        for f in ("inventory.safetensors", "inventory-cues.json", "pictured_cues.npz")
    )
    for k, rows in timings.items():
        agg = {
            metric: {
                p: float(np.percentile([r[metric] for r in rows], v))
                for p, v in (("median", 50), ("p90", 90))
            }
            for metric in ("reader_ms", "writer_ms", "total_ms", "cells")
        }
        agg.update(
            requests=len(rows),
            stops=sum(r["stopped"] for r in rows),
            deployed_parameter_and_cue_bytes=base_bytes
            + (paths[k].stat().st_size if k in paths else 0),
        )
        aggregates[k] = agg
    write_json(OUT / "direct_responses.json", timings)
    write_json(
        report,
        dict(
            page=case["page"],
            entry=case["entry"],
            head=case["head"],
            questions=len(gold),
            count=len(job),
            unique_pngs=len(stored),
            replay_sha=sha(archive_path),
            timings_sha=sha(OUT / "direct_responses.json"),
            aggregates=aggregates,
            cpu=next(
                l.split(":")[-1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            torch=torch.__version__,
        ),
    )
    print({k: round(v["total_ms"]["median"], 2) for k, v in aggregates.items()})


if __name__ == "__main__":
    main()
