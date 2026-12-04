"""Compare authentic held German surfaces with the complete retained phrase graphs."""

import argparse
from collections import Counter
import gzip
from io import BytesIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps

from ilm.tla_phrase_writer import PhraseWriter
from scripts.audit_tla_phrase_capacity import certificates
from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.replay_tla_phrase_capacity import check_witnesses

EVIDENCE = data.PUBLIC.parent
OUTPUT = EVIDENCE / "tla_phrase_held_capacity"
PRIVATE = data.ROOT / "artifacts/tla_phrase_capacity_inputs"
NATIVE = EVIDENCE / "tla_phrase_translation"
MODES = ("context", "ink")


def word_graph(writer, png, mode):
    return [
        {(edge["end"], writer.expand(edge["target_ids"]), 0) for edge in layer}
        for layer in writer.lattice(png, mode=mode)["edges"]
    ]


def summarize(rows):
    counts = Counter()
    for row in rows:
        reports = row["alternatives"]
        reachable = {}
        counts["sources"] += 1
        counts["alternatives"] += len(reports)
        for mode in MODES:
            arms = [report[mode] for report in reports]
            ok = reachable[mode] = any(arm["exact"] for arm in arms)
            emitted = any(arm["beam_exact"] for arm in arms)
            counts[mode + "_reachable"] += ok
            counts[mode + "_emitted_exact"] += emitted
            counts[mode + "_reachable_missed"] += ok and not emitted
            counts[mode + "_phrase_route"] += arms[0]["route"] == "phrase"
            counts[mode + "_multiple_emitting"] += any(
                group["emitting_steps_capped_at_two"] == 2
                for arm in arms
                for group in arm["phrases"]["groups"]
            )
        counts["both_reachable"] += all(reachable.values())
        counts["context_only"] += reachable["context"] and not reachable["ink"]
        counts["ink_only"] += reachable["ink"] and not reachable["context"]
        counts["common_cover"] += any(
            r["common_phrases"]["matching_paths"] for r in reports
        )
    return counts


def evaluate(receipt_sha):
    path = PRIVATE / "receipt.json"
    native.check(
        native.file_hash(path) == receipt_sha, "Wrong external target projection"
    )
    receipt = json.loads(path.read_bytes())
    data.authenticate(
        NATIVE / "freeze.json",
        receipt["native"],
        EVIDENCE / "tla_phrase_relay/freeze.json",
        receipt["relay"],
    )
    native_seal = json.loads((NATIVE / "freeze.json").read_bytes())
    for name, digest in native_seal["bindings"].items():
        native.check(
            native.file_hash(data.ROOT / name) == digest, "Changed bound source " + name
        )
    for name, digest in receipt["files"].items():
        native.check(
            native.file_hash(PRIVATE / name) == digest,
            "Changed target projection " + name,
        )
    native.check(
        native.file_hash(EVIDENCE / "tla_phrase_assessment/exact.json")
        == receipt["exact"],
        "Changed original exact scores",
    )
    writer = PhraseWriter.load(data.ROOT / "models/tla_phrase_writer")
    admits = runpy.run_path(str(data.ROOT / "ilm/visual_lm/phrase_lattice.py"))[
        "admits"
    ]
    rows, reports, sources = [], [], []
    palette = native.train_palette()
    with ZipFile(PRIVATE / "targets.zip") as targets:
        for split in data.SPLITS:
            prefix = "" if split == "dev" else "test_"
            frozen = json.loads((NATIVE / (prefix + "emissions.json")).read_bytes())[
                "cases"
            ]
            panel = {r.id for r in data.panel_inputs(split)}
            with ZipFile(NATIVE / (prefix + "pixels.zip")) as pictures:
                for source, case, gold in zip(
                    data.inputs(split),
                    frozen,
                    native.records(PRIVATE / (split + ".jsonl.gz")),
                    strict=True,
                ):
                    assert source.id == case["id"] == gold["id"]
                    assert native.H(source.png) == case["source"]
                    assert gold["alternatives"]
                    with Image.open(BytesIO(source.png)) as image:
                        ink = ImageOps.invert(image)
                        for x in range(0, ink.width - 31, 32):
                            tile = ink.crop((x, 0, x + 32, 32)).tobytes()
                            palette.setdefault(native.H(tile), tile)
                    graphs = [word_graph(writer, source.png, mode) for mode in MODES]
                    common = [a & b for a, b in zip(*graphs, strict=True)]
                    outputs = {
                        m: native.read(pictures.read(case["arms"][m]["png"] + ".png"))
                        for m in MODES
                    }
                    row = dict(
                        id=source.id,
                        component=source.component,
                        source=case["source"],
                        split=split,
                        panel=source.id in panel,
                        alternatives=[],
                    )
                    for alt in gold["alternatives"]:
                        png = targets.read(alt["png"] + ".png")
                        target = native.words(alt["target"])
                        assert (
                            native.H(png) == alt["png"] and native.read(png) == target
                        )
                        report = certificates(writer, source.png, png)
                        report["target_png_sha256"] = alt["png"]
                        for mode, graph in zip(MODES, graphs, strict=True):
                            arm = report[mode]
                            assert admits(graph, target) == bool(
                                arm["phrases"]["matching_paths"]
                            )
                            arm["beam_exact"] = outputs[mode] == target
                            assert not arm["beam_exact"] or arm["exact"]
                            if arm["route"] == "nearest_fallback":
                                assert arm["beam_exact"] == arm["exact"]
                        assert admits(common, target) == bool(
                            report["common_phrases"]["matching_paths"]
                        )
                        reports.append(report)
                        sources.append(source)
                        row["alternatives"].append(report)
                    rows.append(row)
    checked = check_witnesses(writer, reports, sources, palette)
    totals = {
        s: {
            k: summarize(
                [r for r in rows if r["split"] == s and (k == "all" or r["panel"])]
            )
            for k in ("all", "panel")
        }
        for s in data.SPLITS
    }
    ledger = gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)
    result = dict(
        target_projection=receipt_sha,
        native=receipt["native"],
        relay=receipt["relay"],
        source_sha256=native.file_hash(__file__),
        splits=totals,
        verified_witness_paths=checked,
        independent_word_dp_checks=3 * len(reports),
        rows_sha256=native.H(ledger),
    )
    files = {"result.json": native.dump(result) + b"\n", "rows.jsonl.gz": ledger}
    if OUTPUT.exists():
        for name, content in files.items():
            native.check(
                (OUTPUT / name).read_bytes() == content,
                "Different existing capacity result",
            )
    else:
        with TemporaryDirectory(dir=OUTPUT.parent) as temp:
            stage = Path(temp) / "capacity"
            stage.mkdir()
            for name, content in files.items():
                (stage / name).write_bytes(content)
            stage.rename(OUTPUT)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-projection-sha256", required=True)
    print(json.dumps(evaluate(parser.parse_args().target_projection_sha256), indent=2))
