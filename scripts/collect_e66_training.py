"""Verify both completed, registered E66 runs and export their public aggregate logs."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil


def collect(root, out):
    inputs = json.loads((root / "input.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    report = dict(inputs=inputs, gpu="NVIDIA GeForce RTX 4090 D",
                  evaluation="65,536 held tokens. The joined model fits its share on the first half. Compare network_second_half against joined on the second half.",
                  model="25,829,888 parameters, seeded from scratch, MiniMind tokenizer",
                  scope="Token prediction efficiency comparator. Bilingual visual answer quality is measured separately.",
                  runs={})
    for arm in ("plain", "mixer"):
        folder = root / arm
        end = datetime.fromisoformat((folder / "complete").read_text().strip())
        start = datetime.fromisoformat((folder / "wall-start-latest.txt").read_text().strip())
        log = folder / "log.jsonl"
        rows = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
        if not rows or any(r["mode"] != arm for r in rows) or rows[-1]["trained_seconds"] < 7200:
            raise ValueError(f"Incomplete {arm} comparison")
        if any(r["tokens_seen"] != r["step"] * 16384 or not all(math.isfinite(v) for v in r["bits_per_character"].values()) for r in rows):
            raise ValueError(f"Invalid measurement in {arm}")
        last = rows[-1]
        if last["step"] <= 0 or "network_second_half" not in last["bits_per_character"]:
            raise ValueError(f"Missing comparable scores for {arm}")
        if arm == "mixer" and "joined" not in last["bits_per_character"]:
            raise ValueError("Missing joined score")
        shutil.copyfile(log, out / f"{arm}.jsonl")
        report["runs"][arm] = dict(start_latest=start.isoformat(), end=end.isoformat(),
            latest_invocation_wall_seconds=(end-start).total_seconds(), measured_gpu_training_seconds=last["trained_seconds"],
            evaluations=len(rows), final=last, log_sha256=sha256(log.read_bytes()).hexdigest())
    (out / "workstation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.root, args.out)
