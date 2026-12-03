"""Write a complete definition PNG from one pictured Chinese head and one usage."""

import argparse
import json
from pathlib import Path

from ilm.visual_lm.usage_planner import Planner, output_png


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--example", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "models/visual_usage_planner/planner.joblib",
    )
    p.add_argument("--mode", choices=("planned", "retrieval"), default="planned")
    p.add_argument("--trace", type=Path)
    a = p.parse_args()
    writer = Planner.load(a.model)
    plan, retrieval, trace = writer.native(a.head.read_bytes(), a.example.read_bytes())
    seq = plan if a.mode == "planned" else retrieval
    a.output.write_bytes(output_png(seq, writer.ink))
    if a.trace:
        a.trace.write_text(
            json.dumps(
                dict(
                    mode=a.mode,
                    stop="eos",
                    length=len(seq),
                    verbatim_train=seq in writer.glosses,
                    **(trace if a.mode == "planned" else {}),
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
