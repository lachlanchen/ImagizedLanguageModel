"""Read an original seal crop with the released optical dictionary."""
import argparse
import json
from pathlib import Path

import torch
from ilm.seal_gloss_reader import SealReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="models/seal_gloss_reader")
    parser.add_argument("--arm", default="open_learned",
                        choices=[f"{s}_{m}" for s in ("open", "closed") for m in ("learned", "optical", "pixel", "shuffled")] + ["frequency", "all"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = SealReader.load(args.model).read(args.image.read_bytes())
    selected = result if args.arm == "all" else result["arms"][args.arm]
    print(json.dumps(selected, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
