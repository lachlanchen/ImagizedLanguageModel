"""Recover a morphological analysis and base definition from a cropped English word in print."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import tempfile

import cv2
import torch

from ilm import derivative_ink as ink
from ilm.printed_derivative import MODES, Reader
from scripts.define_from_head import publish


def analyze(reader, raw, mode="greedy", analysis_only=False, writer=None, early=False):
    if analysis_only and writer:
        raise ValueError("Analysis-only mode does not call a writer")
    analysis = reader.predict(raw, mode, early=early)
    canonical = ink.answer(analysis["head"])
    if analysis_only:
        files = {"head.png": canonical}
        trace = dict(analysis=analysis, page_status="analysis_only")
    else:
        files, trace = publish(canonical, analysis, writer)
    for key in ("base", "affix"):
        if analysis[key]:
            files[key + ".png"] = ink.answer(analysis[key])
    trace.update(mode=mode, input_sha256=sha256(raw).hexdigest(),
                 files={name: sha256(blob).hexdigest() for name, blob in files.items()})
    return files, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--mode", choices=MODES, default="greedy")
    p.add_argument("--early", action="store_true", help="Check for an exact majority before searching other spellings")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--writer", choices=("masked", "edit", "nearest"))
    options.add_argument("--analysis-only", action="store_true")
    args = p.parse_args()
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        p.error("Choose an empty or new output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    files, trace = analyze(Reader.load(), args.image.read_bytes(), args.mode, args.analysis_only, args.writer, args.early)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "answer"
        stage.mkdir()
        for name, raw in files.items():
            (stage / name).write_bytes(raw)
        (stage / "analysis.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
        stage.rename(args.out_dir)
    print(json.dumps(trace, ensure_ascii=False))


if __name__ == "__main__":
    main()
