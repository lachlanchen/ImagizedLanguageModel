"""Write one native definition PNG with the released masked writer on GPU0."""

import argparse
import json
from pathlib import Path

import torch

from ilm.derivative_mask_writer import Writer


def move_visible_feature(layer, args):
    # The original motor reads an unseen spelling with NumPy on the CPU.
    return (args[0].to(device=layer.weight.device),)


class DeviceWriter:
    def __init__(self, writer, device):
        self.writer = writer
        self.device = torch.device(device)
        writer.net.to(self.device)
        writer.net.form.register_forward_pre_hook(move_visible_feature)

    @classmethod
    def load(cls, model="models/derivative_mask_writer", device="cuda:0"):
        return cls(Writer.load(model), device)

    def predict(self, source):
        # Reuse the entire published prediction method, including ranking ties.
        with torch.device(self.device):
            return self.writer.predict(source, passes=4)


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/derivative_mask_writer"))
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    for key in ("source", "output", "trace"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    configure()
    result = DeviceWriter.load(args.model, args.device).predict(
        args.source.read_bytes()
    )
    if args.device == "cuda:0":
        torch.cuda.synchronize(0)
    args.output.write_bytes(result.pop("png"))
    args.trace.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["text"])


if __name__ == "__main__":
    main()
