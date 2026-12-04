"""Recover a base and signed affix from one native English headword PNG."""
import argparse
import json
from pathlib import Path

from ilm.pictured_head_analysis import JointReader, MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--arm", choices=("joint", "literal"), default="joint")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    print(json.dumps(JointReader.load(args.model).predict(args.source.read_bytes(), args.arm)))


if __name__ == "__main__":
    main()
