"""Build the untruncated MiniMind stream with bounded memory and verify the old prefix."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from transformers import AutoTokenizer

from scripts.prepare_e66_workstation import BOUNDARY
from scripts.replay_e66_frozen_join import hash_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/e66_workstation"
WORK = ROOT / "artifacts/e66_full_corpus"
TEXT_SHA = "390177ef5e06f03b6d7ded00e0a3c76779314b66cbacb713db4e4c2d0a88c862"
HELD_SHA = "9c2e8e10b85c78625e08bbb0e986a474452743b66d7331e29d2b5296df3639ce"
PREFIX_SHA = "c0aef3417820af04ec651c7d33fae4b8a76e9cbb16226dddf63bfa9037df12e9"
TOKENIZER_SHA = "8c0c0de640cd532fee03d329b95a58c56591b5bc"


def link(dest, source):
    if not dest.exists():
        dest.symlink_to(source)
    if dest.resolve(strict=True) != source.resolve(strict=True):
        raise ValueError(f"Unexpected shared input at {dest}")


def chunks(stream):
    carry = ""
    while True:
        block = stream.read(256_000)
        if not block:
            if carry:
                yield carry
            return
        carry += block
        cut = BOUNDARY.search(carry, max(0, len(carry) - 40_000))
        if cut is not None:
            yield carry[:cut.end()]
            carry = carry[cut.end():]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("train.txt", "heldout.txt", "tok"):
        link(WORK / name, BASE / name)
    stream, held, tokenizer = (WORK / n for n in ("train.txt", "heldout.txt", "tok"))
    if hash_file(stream) != TEXT_SHA or hash_file(held) != HELD_SHA or tokenizer.resolve().name != TOKENIZER_SHA:
        raise ValueError("The shared text or tokenizer differs from the registered E66 inputs")
    dest, receipt = WORK / "all_tokens.npy", WORK / "input.json"
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if hash_file(dest) != result["all_tokens_sha256"]:
            raise ValueError("The sealed full token stream changed")
    else:
        start = perf_counter()
        cfg = json.loads((tokenizer / "tokenizer.json").read_text())
        pre = cfg["pre_tokenizer"]
        if cfg["normalizer"] is not None or pre["type"] != "ByteLevel" or not pre["use_regex"] or pre["add_prefix_space"]:
            raise ValueError("Unexpected pre-tokenizer")
        if any(BOUNDARY.search(t["content"]) for t in cfg["added_tokens"]):
            raise ValueError("Added token may span a chunk boundary")
        if hash_file(BASE / "prefix.npy") != PREFIX_SHA:
            raise ValueError("Original prefix hash mismatch")
        prefix = np.load(BASE / "prefix.npy", mmap_mode="r")
        assert prefix.shape == (50_000_000,)
        tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
        def encode(text):
            return tok(text, add_special_tokens=False, verbose=False)["input_ids"]
        with TemporaryDirectory(dir=WORK) as staging:
            folder = Path(staging)
            count = nchars = 0
            tail = ""
            with stream.open(encoding="utf8") as text, (folder / "tokens.bin").open("wb") as raw:
                for part in chunks(text):
                    if tail and encode(tail) + encode(part[:512]) != encode(tail + part[:512]):
                        raise ValueError("Tokenization disagrees across a chunk boundary")
                    tail = part[-512:]
                    ids = np.asarray(encode(part), dtype=np.int32)
                    checked = min(len(ids), max(0, len(prefix) - count))
                    if checked and not np.array_equal(ids[:checked], prefix[count:count + checked]):
                        raise ValueError(f"Full stream disagrees with original prefix near {count}")
                    ids.tofile(raw)
                    old, count, nchars = count, count + len(ids), nchars + len(part)
                    if count // 25_000_000 != old // 25_000_000:
                        print(f"Tokenized {count:,} training positions", flush=True)
            if count <= len(prefix):
                raise ValueError("Expected a training stream larger than the original prefix")
            raw = np.memmap(folder / "tokens.bin", dtype=np.int32, mode="r", shape=(count,))
            np.save(folder / "all_tokens.npy", raw, allow_pickle=False)
            del raw
            (folder / "all_tokens.npy").replace(dest)
            result = dict(source_sha256=json.loads((BASE/"input.json").read_text())["source_sha256"],
                          train_sha256=TEXT_SHA, heldout_sha256=HELD_SHA, prefix_sha256=PREFIX_SHA,
                          tokenizer_revision=TOKENIZER_SHA, train_tokens=count, train_chars=nchars,
                          heldout_chars=2_000_000, equal_prefix_tokens=len(prefix),
                          all_tokens_sha256=hash_file(dest), preparation_seconds=perf_counter()-start)
            (folder / "input.json").write_text(json.dumps(result, indent=2) + "\n")
            (folder / "input.json").replace(receipt)
    for arm in ("plain", "mixer"):
        path = WORK / arm
        path.mkdir(exist_ok=True)
        link(path / "train_tokens.npy", dest)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
