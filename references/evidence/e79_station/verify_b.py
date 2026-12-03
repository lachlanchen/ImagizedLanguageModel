"""Verify the full B arrays, their A prefix, and held line and text identities.

Run from the repository root. Only counts, hashes and zero-based addresses enter
the public receipt. The supplied data directory may be the private staging path.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


A = Path("artifacts/e66b_like_text/A")
SOURCE = Path("artifacts/e66_workstation/source.jsonl")
TOKENIZER = Path("artifacts/e66_workstation/tok/tokenizer.json")
A_SEAL = Path("references/evidence/e66b_like_text/split_a.json")
FILES = ("train_tokens", "dev_tokens", "test_tokens")
REGISTERED = {
    "scripts/gpu/prepare_like_text.py": "ae0ebc0efd445dda3238d9545191bf9016b39eab59effd4ba7e4cded6090812e",
    "scripts/gpu/held_out_roster.py": "154d5af8ffee31c5b60fa010bda472ef7183bc2ce4d08adb9ea25dd3fc0b22d1",
}


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_hashes(path, size, prefix=0):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    check(arr.shape == (size,) and arr.dtype == np.int32, f"Wrong dtype or dimensions for {path}")
    check(path.stat().st_size == arr.offset + arr.nbytes, f"Unexpected file length for {path}")
    full, payload, first = sha256(), sha256(), sha256()
    remaining = prefix * arr.itemsize
    with path.open("rb") as f:
        full.update(f.read(arr.offset))
        for block in iter(lambda: f.read(4 << 20), b""):
            full.update(block)
            payload.update(block)
            if remaining:
                take = min(remaining, len(block))
                first.update(block[:take])
                remaining -= take
    check(not remaining, "Training prefix truncated")
    return full.hexdigest(), payload.hexdigest(), first.hexdigest()


def intervals(rows, p, *, verify_roles=False):
    """Count overlaps by token, with complete lines and content identities kept distinct."""
    dev, test, untouched = Counter(), Counter(), Counter()
    exposed = Counter()
    role_counts = defaultdict(lambda: dict(lines=0, tokens=0))
    cuts = []
    at = 0
    for r in rows:
        n = r["tokens"]
        end = at + n
        check(n > 0, "Empty encoded held line")
        d = max(0, min(end, p) - at)
        t = max(0, min(end, 2 * p) - max(at, p))
        key = r["sha256"]
        if d:
            dev[key] += d
        if t:
            test[key] += t
        if d or t:
            exposed[key] += 1
        else:
            untouched[key] += 1
        if d and t or (d or t) and n > d + t:
            cuts.append(dict(line=r["line"], rank=r["rank"], sha256=key, first_token=at,
                             tokens=n, dev=d, test=t, unscored_tail=n-d-t))
        role = ("development" if d == n else "development and test" if d and t
                else "test" if t == n else "test in part" if t else "untouched")
        if verify_roles:
            check(role == r["role"], "Wrong per-line interval role")
        role_counts[role]["lines"] += 1
        role_counts[role]["tokens"] += n
        at = end
    check(sum(dev.values()) == sum(test.values()) == p, "Incomplete scoring intervals")
    return dev, test, exposed, untouched, dict(role_counts), cuts


def duplicate_counts(lines):
    return dict(lines=sum(lines.values()), unique_texts=len(lines),
                repeated_texts=sum(n > 1 for n in lines.values()),
                excess_duplicate_lines=sum(n - 1 for n in lines.values()))


def verify(data):
    source_digest = sha256()
    expected_held = []
    lines = 0
    with SOURCE.open("rb") as f:
        for i, raw in enumerate(f):
            source_digest.update(raw)
            digest = sha256(json.loads(raw)["text"].encode()).hexdigest()
            if int(digest[:8], 16) % 100 == 0:
                expected_held.append((digest, i))
            lines += 1
    m = read(data / "manifest.json")
    a = read(A / "manifest.json")
    a_seal = read(A_SEAL)
    check(a_seal["manifest"] == a and a["setting"] == "A" and not a["smoke_test"], "Wrong A seal")
    check(m["setting"] == "B" and not m["smoke_test"] and m["boundary_line"] is None, "Wrong B setting")
    check(m["file_sha256"] == a["file_sha256"] == source_digest.hexdigest(), "Source SHA differs")
    check(m["tokenizer_sha256"] == a["tokenizer_sha256"] == file_hash(TOKENIZER), "Tokenizer SHA differs")
    check(lines == m["lines_read"] and m["training_lines"] == lines - len(expected_held), "Wrong source coverage")
    check(m["held_out_lines"] == len(expected_held), "Wrong held line count")
    check(m["dev_tokens"] == m["test_tokens"] == 65536 and a["train_tokens"] == 50_000_000,
          "Wrong registered dimensions")
    files = {}
    for name in FILES:
        path = data / (name + ".npy")
        prefix = a["train_tokens"] if name == "train_tokens" else 0
        full, payload, head = array_hashes(path, m[name], prefix)
        check(payload == m["sha256"][name], f"Wrong B {name} payload SHA")
        files[path.name] = full
        if prefix:
            _, verified_a, _ = array_hashes(A / path.name, prefix)
            check(head == verified_a == a["sha256"][name], "B prefix differs from independently audited A")

    roster_path = data / "roster.jsonl"
    roster_summary = read(data / "roster.json")
    with roster_path.open() as f:
        rows = [json.loads(line) for line in f]
    check([(r["sha256"], r["line"]) for r in rows] == sorted(expected_held), "Incomplete or reordered roster")
    at = 0
    for i, r in enumerate(rows):
        check((r["rank"], r["first_token"]) == (i, at), "Noncontiguous roster")
        at += r["tokens"]
    check(roster_summary["split"] == {k: m[k] for k in ("setting", "file_sha256", "tokenizer_sha256", "sha256", "smoke_test")},
          "Roster does not bind these arrays")
    check(roster_summary["first_tokens_are_the_folders_development_and_test_tokens"] is True and
          roster_summary["held_out_lines"] == len(rows) and roster_summary["held_out_tokens"] == at and
          roster_summary["roster_sha256"] == file_hash(roster_path), "Roster proof failed")
    dev, test, exposed, untouched, roles, cuts = intervals(rows, m["dev_tokens"], verify_roles=True)
    check(roles == roster_summary["by_role"] and sum(exposed.values()) == m["held_out_lines_used"],
          "Interval role recount failed")
    # Previously exposed A texts can fall after B's test cut when the full hash pool grows.
    for name in ("dev_tokens", "test_tokens"):
        check(array_hashes(A / (name + ".npy"), a[name])[1] == a["sha256"][name], f"Changed A {name}")
    a_rows = [r for r in rows if r["line"] < a["boundary_line"]]
    ad, atest, a_exposed, _, _, a_cuts = intervals(a_rows, a["dev_tokens"])
    check(len(a_rows) == a["held_out_lines"] and sum(a_exposed.values()) == a["held_out_lines_used"],
          "A scoring roster differs from sealed A")
    a_shared = ad.keys() & atest.keys()
    check(len(a_shared) == a_seal["dev_test_shared_content_hashes"] and
          {"dev": sum(ad[k] for k in a_shared), "test": sum(atest[k] for k in a_shared)}
          == a_seal["held_tokens_from_shared_content"], "A cut recount differs from sealed A")
    a_cross = [r for r in a_cuts if r["dev"] and r["test"]]
    check([r["line"] for r in a_cross] == [a_seal["boundary_document"]["zero_based_source_line"]],
          "A cut line differs")
    crosses = sorted(untouched.keys() & exposed.keys())
    prior = sorted(untouched.keys() & a_exposed.keys())
    shared = sorted(dev.keys() & test.keys())
    for name in ("manifest.json", "roster.jsonl", "roster.json"):
        files[name] = file_hash(data / name)
    for path, expected in REGISTERED.items():
        check(file_hash(Path(path)) == expected, f"Registered file differs: {path}")
    protocol = Path("references/learner_over_like_text_protocol.md")
    verifier = Path(__file__).resolve()
    old_path = Path("artifacts/e66_full_corpus/input.json")
    old = read(old_path)
    check(old["source_sha256"] == m["file_sha256"], "Old source comparison uses a different release")
    return dict(
        status="pass", data_path="artifacts/e66b_like_text/B", registration_commit="de5824bce41d8ede31d99d3627cc5403e279c8f2",
        manifest=m, files_sha256=files, registered_scripts_sha256=REGISTERED,
        held_out_tokens=at, held_lines_by_role=roles, boundary_documents=cuts,
        dev_test_shared_texts=shared, shared_text_tokens=dict(dev=sum(dev[k] for k in shared),
                                                             test=sum(test[k] for k in shared)),
        duplicates=dict(exposed=duplicate_counts(exposed), untouched=duplicate_counts(untouched),
                        shared_texts=crosses, exposed_lines_of_shared_text=sum(exposed[k] for k in crosses),
                        untouched_lines_of_shared_text=sum(untouched[k] for k in crosses)),
        previous_A_intersection=dict(A_exposed=duplicate_counts(a_exposed),
            B_untouched_texts_already_exposed_in_A=len(prior),
            B_untouched_lines_already_exposed_in_A=sum(untouched[k] for k in prior),
            B_untouched_lines_with_text_in_either_scoring_pool=sum(untouched[k] for k in set(prior) | set(crosses)),
            B_untouched_unique_texts_outside_both_scoring_pools=len(untouched.keys()-exposed.keys()-a_exposed.keys())),
        A_training_prefix=dict(tokens=a["train_tokens"], raw_token_sha256=a["sha256"]["train_tokens"],
                               verified_equal=True, audit_sha256=file_hash(A_SEAL)),
        registered_dev_test_reencoding_exact=True, independently_verified_full_source_roster=True,
        source_sha256_checked=True, token_payload_sha256_checked=True,
        implementation_sha256={p.name: file_hash(p) for p in
                               (protocol, verifier, verifier.with_name("prepare_b.sh"))},
        original_E66=dict(receipt_sha256=file_hash(old_path), train_tokens=old["train_tokens"],
                          heldout_characters=old["heldout_chars"], same_source_file=True,
                          B_train_tokens=m["train_tokens"], split="original contiguous tail vs B text-hash partition"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        result = read(args.receipt)
        check(result["status"] == "pass" and set(result["files_sha256"]) == {
            "train_tokens.npy", "dev_tokens.npy", "test_tokens.npy", "manifest.json", "roster.jsonl", "roster.json"
        }, "Incomplete published receipt")
        for name, expected in result["files_sha256"].items():
            check(file_hash(args.data / name) == expected, f"Changed published {name}")
    else:
        result = verify(args.data)
        if args.receipt.exists():
            check(read(args.receipt) == result, "Existing receipt differs")
        else:
            args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("PASS", args.data, result["manifest"]["train_tokens"], result["held_out_tokens"], flush=True)
