"""Independently replay the published TRAIN row map through the sealed translation reader."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from scripts.etym import cache_bilingual_sentence_targets as cache

COMPLETE = "8caa533ad8d76f48749162df4f38aa7c94955f8b3133367920169cfed3bf3123"
PUBLIC = cache.corpus.OUT / "cache_plan"
PLAN = "250be92adbcc9c12160c7fd5450a890e34a1efd30086a4e633a0d1ebe4265773"


def recount(root):
    home = root / "translation"
    reader = cache.Targets(root, expected_sha256=COMPLETE)
    cache.require(cache.H(PUBLIC / "manifest.json") == PLAN, "Wrong public plan")
    manifest = cache.json_file(PUBLIC / "manifest.json")
    for name, digest in manifest["files"].items():
        cache.require(cache.H(PUBLIC / name) == digest, "Public index changed")

    keys = (PUBLIC / "keys.txt").read_text().splitlines()
    hashes = []
    records = []
    all_bytes = sha256()
    for start in range(0, len(keys), manifest["shard_rows"]):
        shard = home / "shards" / f"{start:07d}" / "vectors.npy"
        array = np.load(shard, mmap_mode="r", allow_pickle=False)
        for i, vector in enumerate(array, start):
            payload = vector.tobytes()
            digest = sha256(payload).hexdigest()
            hashes.append(digest)
            records.append(
                dict(
                    index=i,
                    string_sha256=keys[i],
                    vector_sha256=digest,
                    norm=float(np.linalg.norm(vector.astype(np.float64))),
                )
            )
            all_bytes.update(payload)

    hits = Counter()
    ids = set()
    for row in cache.corpus.data.native.read_rows(PUBLIC / "rows.jsonl.gz"):
        rid, index = row["id"], row["index"]
        cache.require(rid not in ids and row["table"] == "translation", "Invalid row")
        ids.add(rid)
        answer = reader[rid]
        cache.require(
            sha256(answer.tobytes()).hexdigest() == hashes[index],
            f"Row lookup differs at {rid}",
        )
        hits[index] += 1
    cache.require(
        len(ids) == manifest["row_count"]
        and ids == reader.rows.keys()
        and set(hits) == set(range(len(keys)))
        and len(records) == len(keys),
        "Incomplete lookup coverage",
    )

    # Count backend completions directly, including any repeated or truncated requests.
    with (home / "backend.log").open("rb") as log:
        releases = [
            m
            for line in log
            if (
                m := re.search(
                    rb"stop processing: n_tokens = (\d+), truncated = (\d+)", line
                )
            )
        ]
    cache.require(
        len(releases) == len(keys) and all(int(m[2]) == 0 for m in releases),
        "Unexpected production completion count or truncation",
    )

    index_file = home / "vector_index.jsonl.gz"
    cache.corpus.json_rows(index_file, records)
    result = dict(
        complete_sha256=COMPLETE,
        plan_sha256=PLAN,
        verification_sha256=cache.H(home / "verification.json"),
        public_index_sha256=manifest["files"],
        row_ids_replayed=len(ids),
        unique_indices=len(hits),
        first_index=min(hits),
        last_index=max(hits),
        indices_shared_by_multiple_ids=sum(n > 1 for n in hits.values()),
        max_ids_per_index=max(hits.values()),
        mismatched_lookups=0,
        ordered_vector_payload_sha256=all_bytes.hexdigest(),
        private_vector_index=index_file.name,
        private_vector_index_sha256=cache.H(index_file),
        norm_range=[min(r["norm"] for r in records), max(r["norm"] for r in records)],
        backend_completed=len(releases),
        backend_truncated=0,
        backend_token_range=[
            min(int(m[1]) for m in releases),
            max(int(m[1]) for m in releases),
        ],
        backend_log_sha256=cache.H(home / "backend.log"),
        implementation_sha256=cache.H(Path(__file__)),
    )
    cache.require(
        result["ordered_vector_payload_sha256"]
        == cache.json_file(home / "verification.json")["vector_ordered_payload_sha256"],
        "Concatenated digest differs",
    )
    cache.corpus.dump(home / "lookup_replay.json", result)
    print(cache.H(home / "lookup_replay.json"))


if __name__ == "__main__":
    recount(cache.DEFAULT)
