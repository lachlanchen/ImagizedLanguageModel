"""E66b, step 1: training, development and test tokens of MiniMind's file by the registered hash rule.

Protocol: references/training_beside_the_mixer_like_text_protocol.md.

A line of pretrain_t2t_mini.jsonl is held out when the first eight hexadecimal digits of the SHA-256 of its
`text` field, read as a number, are divisible by 100. All other lines are training text, in file order. The
held-out lines are put in the order of their full SHA-256; the first 65,536 tokens of them are the development
tokens and the next 65,536 the test tokens.

Every line is tokenised by itself with a line end after it (E66 joined the `text` fields by line ends and
tokenised the whole; a line end is a piece of its own for this tokenizer, so the tokens are the same).

  setting A   training tokens: the first 50,000,000 tokens of the training lines; held-out lines: only those
              that stand before the line holding the 50,000,000th training token
  setting B   every training line; every held-out line

  python3 scripts/gpu/prepare_like_text.py --jsonl pretrain_t2t_mini.jsonl --tokenizer ./tok --setting A --out runs/e66b_A/data

Writes train_tokens.npy, dev_tokens.npy, test_tokens.npy and manifest.json (counts, the boundary line, the
characters of the development and test intervals, and the SHA-256 of the file and of each array) into --out.
--lines and a smaller --train-tokens exist for a smoke test only and are recorded in the manifest.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def held_out(text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100 == 0, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--setting", choices=("A", "B"), required=True)
    ap.add_argument("--train-tokens", type=int, default=50_000_000, help="setting A: the registered 50,000,000")
    ap.add_argument("--part-tokens", type=int, default=65536, help="tokens of the development part and of the test part")
    ap.add_argument("--lines", type=int, default=0, help="read only the first N lines (smoke test only)")
    ap.add_argument("--batch-lines", type=int, default=2048)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out / 'manifest.json'} exists: this split is already written")

    whole = hashlib.sha256()
    with open(a.jsonl, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            whole.update(block)

    limit = a.train_tokens if a.setting == "A" else None
    parts, n_train = [], 0
    held = []  # (digest, line number, text)
    batch = []  # (line number, text)
    boundary = None  # setting A: the number of the training line that holds the last training token
    lines = train_lines = 0

    def flush():
        nonlocal n_train, boundary, train_lines
        if not batch:
            return
        for (number, _), ids in zip(batch, tok([t + "\n" for _, t in batch], add_special_tokens=False)["input_ids"]):
            if boundary is not None:
                break
            parts.append(np.asarray(ids, np.int32))
            n_train += len(ids)
            train_lines += 1
            if limit is not None and n_train >= limit:
                boundary = number
        batch.clear()

    with open(a.jsonl, encoding="utf-8") as f:
        for number, line in enumerate(f):
            if a.lines and number >= a.lines:
                break
            lines += 1
            text = json.loads(line)["text"]
            is_held, digest = held_out(text)
            if is_held:
                held.append((digest, number, text))
            else:
                batch.append((number, text))
                if len(batch) >= a.batch_lines:
                    flush()
            if boundary is not None:
                break
        flush()
    if limit is not None and boundary is None:
        raise SystemExit(f"the lines read hold {n_train:,} training tokens, fewer than the {limit:,} asked for")

    train = np.concatenate(parts)
    if limit is not None:
        train = train[:limit]
        held = [h for h in held if h[1] < boundary]
    held.sort()
    need = 2 * a.part_tokens
    got, used = [], 0
    for _, _, text in held:
        ids = tok(text + "\n", add_special_tokens=False)["input_ids"]
        got.append(np.asarray(ids, np.int32))
        used += 1
        if sum(len(g) for g in got) >= need:
            break
    stream = np.concatenate(got) if got else np.zeros(0, np.int32)
    if len(stream) < need:
        raise SystemExit(f"the held-out lines hold {len(stream):,} tokens, fewer than the {need:,} needed")
    dev, test = stream[: a.part_tokens], stream[a.part_tokens : need]

    sha = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    np.save(out / "train_tokens.npy", train)
    np.save(out / "dev_tokens.npy", dev)
    np.save(out / "test_tokens.npy", test)
    manifest = dict(
        protocol="references/training_beside_the_mixer_like_text_protocol.md",
        setting=a.setting,
        rule="held out when int(sha256(text)[:8], 16) % 100 == 0; held-out lines in the order of their full sha256",
        file_sha256=whole.hexdigest(),
        tokenizer_sha256=hashlib.sha256((Path(a.tokenizer) / "tokenizer.json").read_bytes()).hexdigest(),
        lines_read=lines,
        training_lines=train_lines,
        boundary_line=boundary,
        held_out_lines=len(held),
        held_out_lines_used=used,
        train_tokens=int(len(train)),
        dev_tokens=int(len(dev)),
        test_tokens=int(len(test)),
        dev_characters=len(tok.decode(dev.tolist())),
        test_characters=len(tok.decode(test.tolist())),
        characters="the length of the decoded interval of tokens",
        sha256=dict(train_tokens=sha(train), dev_tokens=sha(dev), test_tokens=sha(test)),
        smoke_test=bool(a.lines or (a.setting == "A" and a.train_tokens != 50_000_000) or a.part_tokens != 65536),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
