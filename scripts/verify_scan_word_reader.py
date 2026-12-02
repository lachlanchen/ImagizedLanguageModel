"""Recount archived private outcomes, replay the released reader, and verify one normal CLI call."""

import argparse
import json
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from scripts.etym.dictionary_parts import MODEL, RELEASE, WORK, cell, read_json, sha
from scripts.etym.prepare_reference_shelf import PRIVATE
from scripts.train_dictionary_parts import EVID, write_json
from scripts.write_dictionary_part import ScanReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recover-report",
        action="store_true",
        help="Recount saved predictions after the first report serialization failed",
    )
    a = parser.parse_args()
    letter_path = MODEL / "scan_letters.npy"
    if not letter_path.exists():
        np.save(letter_path, np.stack([cell(chr(k), 0) for k in range(97, 123)]))
    torch.set_num_threads(2)
    reader = ScanReader()
    recap = {}
    for key in ("jin", "ayto"):
        with np.load(PRIVATE / (key + "_scan_readings.npz")) as z:
            recap[key] = dict(
                n=len(z["words"]),
                spelled=int((z["words"] == z["read"]).sum()),
                part=int((z["output"] == z["expected"]).sum()),
                direct=int((z["direct"] == z["expected"]).sum()),
                canonical=int((z["canonical"] == z["expected"]).sum()),
            )
    with np.load(PRIVATE / "jin_fresh_readings.npz") as z:
        recap["fresh"] = {
            "n": len(z["words"]),
            "correct": int((z["words"] == z["read"]).sum()),
        }
    with np.load(PRIVATE / "word_strip_training.npz") as z:
        train = z["words"][z["splits"] == "train"]
    with np.load(PRIVATE / "ayto_scan_test.npz") as z:
        reserved = set(z["reserved"])
    matched = 0
    cli_matches = 0
    with np.load(PRIVATE / "scan_test.npz") as z, np.load(
        PRIVATE / "jin_scan_readings.npz"
    ) as expected:
        assert np.array_equal(z["words"], expected["words"])
        with np.load(PRIVATE / "jin_fresh_readings.npz") as fresh:
            held = reserved | set(z["words"]) | set(fresh["words"])
        assert not set(train) & held
        for i, im in enumerate(z["direct"]):
            gray = 255 - im
            pix, symbols = reader.read(gray)
            spell = "".join(chr(96 + k) for k in symbols)
            assert spell == expected["read"][i]
            idx = reader.parts.labels.index(["en", str(expected["output"][i])])
            assert np.array_equal(pix, reader.parts.images[idx])
            matched += 1
            if i == 0:
                sample = WORK / "private-input.png"
                result = WORK / "private-answer.png"
                Image.fromarray(gray).save(sample)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.write_dictionary_part",
                        "--image",
                        str(sample),
                        "--task",
                        "en",
                        "--scan",
                        "--output",
                        str(result),
                    ],
                    check=True,
                )
                with Image.open(result) as written:
                    assert np.array_equal(255 - np.asarray(written), pix)
                cli_matches += 1
    if a.recover_report:
        dest = EVID / "scan_reader.json"
        if dest.exists():
            raise FileExistsError("Report already exists")
        log = WORK / "scan-training.log"
        partial = {
            int(e): float(v)
            for e, v in re.findall(r"^(\d+) ([\d.]+)$", log.read_text(), re.M)
        }
        if "Object of type int64 is not JSON serializable" not in log.read_text():
            raise RuntimeError("Unexpected recovery condition")
        available = {
            r["word"]
            for r in read_json(RELEASE / "en.jsonl.gz")
            if r["split"] == "train"
        } - held
        summary = dict(
            jin_fresh=recap["fresh"],
            jin_parts=recap["jin"],
            ayto=dict(recap["ayto"], reserved=len(reserved)),
            real_train=len(train),
            distinct_real_train=len(set(train)),
            synthetic=min(10000, len(available)),
            recorded_epoch_losses=partial,
            seconds=None,
            peak=None,
            parameters=sum(p.numel() for p in reader.front.parameters()),
            weights=sha(MODEL / "scan_front.safetensors"),
            epochs=40,
            criterion=bool(
                recap["fresh"]["correct"] / recap["fresh"]["n"] >= 0.75
                and recap["jin"]["part"] > recap["jin"]["direct"]
            ),
            recovery="The fit and resource checks finished. Final JSON serialization failed on a NumPy scalar. Counts recomputed from saved per-item predictions. Exact time and peak allocation were not persisted. No refit.",
        )
        write_json(dest, summary)
    result = json.loads((EVID / "scan_reader.json").read_text())
    assert recap["jin"] == result["jin_parts"] and recap["fresh"] == result["jin_fresh"]
    assert dict(recap["ayto"], reserved=len(reserved)) == result["ayto"]
    assert matched == recap["jin"]["n"] and cli_matches == 1
    write_json(
        EVID / "scan_replay.json",
        dict(
            jin_word_and_output_pixel_matches=matched,
            cli_matches=cli_matches,
            weights=sha(MODEL / "scan_front.safetensors"),
            letters=sha(MODEL / "scan_letters.npy"),
        ),
    )


if __name__ == "__main__":
    main()
