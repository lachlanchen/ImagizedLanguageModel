"""Prepare Claude's registered MiniMind comparison with bounded tokenizer memory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

SOURCE_SHA = "6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c"
TOKEN_LIMIT = 50_000_000
HOLD_CHARS = 2_000_000
# With GPT-2's ByteLevel regex, punctuation and a following Chinese letter are
# separate pre-tokens. The tokenizer has no normalizer or implicit space prefix.
BOUNDARY = re.compile(r"[。！？](?=[\u4e00-\u9fff])")


def split_text(source, root):
    digest = sha256()
    tail = ""
    pieces = []
    with source.open("rb") as raw, (root / "train.txt.tmp").open("w", encoding="utf8") as train:
        for i, line in enumerate(raw):
            digest.update(line)
            pieces.append(("\n" if i else "") + json.loads(line)["text"])
            if len(pieces) == 2048:
                tail += "".join(pieces)
                pieces.clear()
                train.write(tail[:-HOLD_CHARS])
                tail = tail[-HOLD_CHARS:]
        tail += "".join(pieces)
        train.write(tail[:-HOLD_CHARS])
    if digest.hexdigest() != SOURCE_SHA or len(tail) < HOLD_CHARS:
        raise ValueError("Unexpected dataset or short text stream")
    (root / "heldout.txt").write_text(tail[-HOLD_CHARS:], encoding="utf8")
    (root / "train.txt.tmp").replace(root / "train.txt")


def token_prefix(root):
    config = json.loads((root / "tok/tokenizer.json").read_text())
    pre = config["pre_tokenizer"]
    if (config["normalizer"] is not None or pre["type"] != "ByteLevel"
            or not pre["use_regex"] or pre["add_prefix_space"]
            or any(BOUNDARY.search(t["content"]) for t in config["added_tokens"])):
        raise ValueError("The safe split requires the pinned ByteLevel tokenizer")
    tok = AutoTokenizer.from_pretrained(root / "tok", local_files_only=True)
    encode = lambda s: tok(s, add_special_tokens=False, verbose=False)["input_ids"]
    dest = root / "prefix.npy"
    array = np.lib.format.open_memmap(root / "prefix.tmp.npy", mode="w+", dtype=np.int32, shape=(TOKEN_LIMIT,))
    cursor, carry, previous = 0, "", ""
    with (root / "train.txt").open(encoding="utf8") as text:
        while cursor < TOKEN_LIMIT:
            chunk = text.read(256_000)
            if not chunk:
                raise ValueError("Training prefix exhausted")
            carry += chunk
            cut = BOUNDARY.search(carry, len(carry) - 40_000)
            if cut is None:
                continue
            part, carry = carry[:cut.end()], carry[cut.end():]
            # Test the optical-independent input preparation directly at every cut.
            if previous and encode(previous) + encode(part[:512]) != encode(previous + part[:512]):
                raise ValueError("Token boundary mismatch")
            previous = part[-512:]
            ids = encode(part)[:TOKEN_LIMIT - cursor]
            array[cursor:cursor + len(ids)] = ids
            cursor += len(ids)
    array.flush()
    del array
    (root / "prefix.tmp.npy").replace(dest)
    for mode in ("plain", "mixer"):
        directory = root / mode
        directory.mkdir(exist_ok=True)
        target = directory / "train_tokens.npy"
        if not target.exists():
            target.symlink_to("../prefix.npy")
    result = dict(source_sha256=SOURCE_SHA, train_tokens=TOKEN_LIMIT, heldout_chars=HOLD_CHARS,
                  tokenizer_revision="8c0c0de640cd532fee03d329b95a58c56591b5bc",
                  prefix_sha256=sha256(dest.read_bytes()).hexdigest())
    (root / "input.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    if (root / "input.json").exists():
        raise SystemExit("Prepared inputs already exist")
    split_text(root / "source.jsonl", root)
    token_prefix(root)
