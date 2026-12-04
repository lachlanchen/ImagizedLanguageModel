"""Predict a Shuowen-style short opening from one seal crop."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from ilm.seal_radical_reading import ARMS, Reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="radical")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    reader = Reader.load()
    image = args.image.read_bytes()
    record, pixels = reader.read(image)
    answer = record["arms"][args.arm]
    top = sorted(zip(reader.writer.radicals, record["q"]), key=lambda rp: (-rp[1], rp[0]))[:5]
    output = dict(source=sha256(image).hexdigest(), arm=args.arm, radical_top1=record["radical_top1"],
                  radical_top5=top, **answer)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if answer["png"]:
        (args.out_dir / "answer.png").write_bytes(pixels[answer["png"]])
    elif (args.out_dir / "answer.png").exists():
        raise FileExistsError("Use a new output directory for an unsupported spelling")
    payload = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    (args.out_dir / "answer.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
