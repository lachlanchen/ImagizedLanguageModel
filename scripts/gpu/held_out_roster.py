"""The held-out lines of a like-text split, by name: which were read as development and test tokens, and which no test has read.

For a split written by scripts/gpu/prepare_like_text.py into --data (its manifest tells the setting, the lines read
and, for setting A, the boundary line). Recomputes the hash rule over the file, puts the held-out lines in the
order of their SHA-256, tokenises them in that order, and checks that the first tokens are exactly the folder's
development and test tokens.

  python3 scripts/gpu/held_out_roster.py --jsonl pretrain_t2t_mini.jsonl --tokenizer ./tok --data runs/e66b_B/data

Writes into --data (or --out):
  roster.jsonl   one line a held-out line: its rank in the hash order, its number in the file, the SHA-256 of its
                 text, its tokens, its place in the held-out stream of tokens, and its role
  roster.json    lines and tokens by role, the SHA-256 of roster.jsonl, and the check against the folder's tokens

Roles: "development", "development and test" (the line the cut between the two falls in), "test",
"test in part" (the line the end of the test tokens falls in), "untouched". No text is written. The untouched
lines are read by no test until a registered protocol says so.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--batch-lines", type=int, default=2048)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    data = Path(a.data)
    out = Path(a.out) if a.out else data
    if (out / "roster.json").exists():
        raise SystemExit(f"{out / 'roster.json'} exists: this roster is written")
    man = json.loads((data / "manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if hashlib.sha256((Path(a.tokenizer) / "tokenizer.json").read_bytes()).hexdigest() != man["tokenizer_sha256"]:
        raise SystemExit("this is not the tokenizer the split was made with")
    whole = hashlib.sha256()
    with open(a.jsonl, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            whole.update(block)
    if whole.hexdigest() != man["file_sha256"]:
        raise SystemExit("this is not the file the split was made from")

    held = []  # (digest, line number, text)
    with open(a.jsonl, encoding="utf-8") as f:
        for number, line in enumerate(f):
            if number >= man["lines_read"]:
                break
            text = json.loads(line)["text"]
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if int(digest[:8], 16) % 100 == 0 and (man["boundary_line"] is None or number < man["boundary_line"]):
                held.append((digest, number, text))
    held.sort()
    if len(held) != man["held_out_lines"]:
        raise SystemExit(f"{len(held):,} held-out lines found, the manifest says {man['held_out_lines']:,}")

    P = man["dev_tokens"]
    assert man["test_tokens"] == P
    rows, first, at = [], [], 0
    for i in range(0, len(held), a.batch_lines):
        batch = held[i : i + a.batch_lines]
        for (digest, number, _), ids in zip(batch, tok([t + "\n" for _, _, t in batch], add_special_tokens=False)["input_ids"]):
            start, end = at, at + len(ids)
            at = end
            if start < 2 * P:
                first.append(np.asarray(ids, np.int32))
            role = ("development" if end <= P else "development and test" if start < P else "test" if end <= 2 * P else "test in part" if start < 2 * P else "untouched")
            rows.append(dict(rank=len(rows), line=number, sha256=digest, tokens=len(ids), first_token=start, role=role))
    stream = np.concatenate(first)[: 2 * P]
    same = bool(np.array_equal(stream[:P], np.load(data / "dev_tokens.npy")) and np.array_equal(stream[P:], np.load(data / "test_tokens.npy")))
    if not same:
        raise SystemExit("the first held-out tokens are not the folder's development and test tokens: no roster written")

    out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r) + "\n" for r in rows)
    (out / "roster.jsonl").write_text(body)
    by = {}
    for r in rows:
        b = by.setdefault(r["role"], dict(lines=0, tokens=0))
        b["lines"] += 1
        b["tokens"] += r["tokens"]
    res = dict(split=dict(setting=man.get("setting"), file_sha256=man["file_sha256"], tokenizer_sha256=man["tokenizer_sha256"], sha256=man["sha256"], smoke_test=bool(man.get("smoke_test"))),
               rule=man["rule"], held_out_lines=len(rows), held_out_tokens=int(at), by_role=by, first_tokens_are_the_folders_development_and_test_tokens=same,
               roster_sha256=hashlib.sha256(body.encode()).hexdigest(), untouched="read by no test until a registered protocol says so")
    (out / "roster.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
