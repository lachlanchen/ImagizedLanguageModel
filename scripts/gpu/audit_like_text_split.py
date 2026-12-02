"""Independently reconstruct the published E66b prefix and both scoring intervals.

Use the serialized Rust tokenizer, the source JSONL and the registered split.
Emit counts and checksums only. No learned state or target probabilities are read.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
LATIN = re.compile(r"[A-Za-z]")


def file_digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def count_script(counts, text):
    counts["characters"] += len(text)
    counts["han"] += len(CJK.findall(text))
    counts["ascii_letters"] += len(LATIN.findall(text))


def audit(source, tokenizer_file, prepared):
    manifest = json.loads((prepared / "manifest.json").read_text())
    if manifest["setting"] != "A" or manifest["smoke_test"]:
        raise ValueError("Expected the registered 50-million-token training prefix")
    for path, key in ((source, "file_sha256"), (tokenizer_file, "tokenizer_sha256")):
        if file_digest(path) != manifest[key]:
            raise ValueError(f"Digest mismatch for {path.name}")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    arrays = {key: np.load(prepared / (key + "_tokens.npy"), mmap_mode="r")
              for key in ("train", "dev", "test")}
    for key, size in (("train", 50_000_000), ("dev", 65_536), ("test", 65_536)):
        array = arrays[key]
        if array.shape != (size,) or array.dtype != np.int32:
            raise ValueError(f"Unexpected {key} array dimensions or dtype")
        if sha256(array).hexdigest() != manifest["sha256"][key + "_tokens"]:
            raise ValueError(f"Corrupt {key} array")

    held = []
    cursor = 0
    training_lines = 0
    training_script = Counter()
    with source.open(encoding="utf-8") as stream:
        indexed = enumerate(stream)
        while cursor < len(arrays["train"]):
            batch = list(islice(indexed, 512))
            if not batch:
                raise ValueError("Training source ended before its registered boundary")
            items = []
            for number, line in batch:
                text = json.loads(line)["text"]
                digest = sha256(text.encode()).digest()
                if int.from_bytes(digest[:4], "big") % 100 == 0:
                    held.append((digest, number, text))
                else:
                    items.append((number, text + "\n"))
            encodings = tokenizer.encode_batch([text for _, text in items],
                                               add_special_tokens=False)
            for (number, text), encoded in zip(items, encodings, strict=True):
                used = min(len(encoded.ids), len(arrays["train"]) - cursor)
                if not np.array_equal(arrays["train"][cursor:cursor + used], encoded.ids[:used]):
                    raise ValueError(f"Training IDs differ at source line {number}")
                count_script(training_script, text if used == len(encoded.ids)
                             else tokenizer.decode(encoded.ids[:used], skip_special_tokens=False))
                cursor += used
                training_lines += 1
                if cursor == len(arrays["train"]):
                    boundary = number
                    break
    held = sorted(row for row in held if row[1] < boundary)
    if (boundary, training_lines, len(held)) != (manifest["boundary_line"],
            manifest["training_lines"], manifest["held_out_lines"]):
        raise ValueError("Line accounting disagrees with acquired split")

    target = np.concatenate((arrays["dev"], arrays["test"]))
    midpoint = len(arrays["dev"])
    membership = {"dev": Counter(), "test": Counter()}
    cursor = used_lines = 0
    split_line = None
    for digest, number, text in held:
        ids = tokenizer.encode(text + "\n", add_special_tokens=False).ids
        if not ids:
            continue
        end = min(cursor + len(ids), len(target))
        if not np.array_equal(target[cursor:end], ids[:end - cursor]):
            raise ValueError(f"Scoring IDs differ at source line {number}")
        if cursor < midpoint:
            membership["dev"][digest] += min(midpoint, end) - cursor
        if end > midpoint:
            membership["test"][digest] += end - max(midpoint, cursor)
        if cursor < midpoint < end:
            split_line = dict(zero_based_source_line=number, dev_tokens=midpoint - cursor,
                              test_tokens=end - midpoint)
        cursor = end
        used_lines += 1
        if end == len(target):
            break
    if cursor != len(target) or used_lines != manifest["held_out_lines_used"]:
        raise ValueError("Held row count or interval length mismatch")

    script = {"train": dict(training_script)}
    for key in ("dev", "test"):
        counts = Counter()
        count_script(counts, tokenizer.decode(arrays[key].tolist(), skip_special_tokens=False))
        script[key] = dict(counts)
    shared = membership["dev"].keys() & membership["test"].keys()
    return dict(setting="A", manifest=manifest, reconstructed_token_counts={
        k: int(len(v)) for k, v in arrays.items()}, script=script,
        script_count_method="Source lines including line ends for training, partial final line decoded; "
        "complete decoded intervals for held scores. Han ranges and ASCII A-Z/a-z are counted.",
        training_and_held_digest_partitions_disjoint=True, held_documents_used=used_lines,
        dev_test_shared_content_hashes=len(shared), boundary_document=split_line,
        held_tokens_from_shared_content={k: sum(v[d] for d in shared)
                                         for k, v in membership.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.tokenizer, args.prepared)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
