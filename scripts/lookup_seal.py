"""Look up a seal image in the released open Shuowen gallery on one CPU."""

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="models/seal_gloss_reader")
    parser.add_argument("--html", type=Path, help="Write a self-contained source and exemplar card")
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

    import torch
    from ilm.seal_lexical_lookup import LexicalLookup
    from scripts.read_seal_gloss import write_card

    torch.set_num_threads(1)
    lookup = LexicalLookup.load(args.model)
    source = args.image.read_bytes()
    record = lookup.read(source)
    if args.html:
        write_card(args.html, source, lookup.reader, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
