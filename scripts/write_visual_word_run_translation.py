"""Translate one pictured Chinese source by masked word-image prediction on CPU."""

import argparse
import json
from pathlib import Path
import torch
from ilm.visual_lm.word_run_translation import WordRunTranslator
from scripts.write_visual_usage import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, default=ROOT / "models/visual_word_run_translation"
    )
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--passes", type=int, choices=[1, 4], default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = WordRunTranslator.load(a.model).generate(a.source.read_bytes(), a.passes)
    a.output.write_bytes(result.pop("png"))
    if a.trace:
        a.trace.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result["stop"], result["length"])


if __name__ == "__main__":
    main()
