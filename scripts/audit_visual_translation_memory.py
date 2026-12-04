"""Replay every packaged optical retrieval address and its first FIT teacher vector."""

import gzip
import json
from pathlib import Path

import numpy as np

from scripts.etym import visual_translation_partition as data

MODEL = data.corpus.ROOT / "models/visual_translation_writer"
OUT = data.corpus.ROOT / "references/evidence/visual_translation_audit"
MEMORY_SHA = "43abb21f2d813b278e703052d99f3c5674036bbcfb06f773b32afa3ac3941eca"
PARTITION_SHA = "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0"
H, require = data.H, data.require


def checked_json(path, sha):
    require(H(path) == sha, "Changed " + str(path.name))
    return json.loads(path.read_bytes())


def check():
    d = MODEL / "memory"
    release = checked_json(d / "index.json", MEMORY_SHA)
    require(H(data.RECEIPT) == PARTITION_SHA, "Changed FIT partition")
    for name, h in release["bindings"].items():
        require(H(data.corpus.ROOT / name) == h, "Memory binding differs")
    for name, h in release["files"].items():
        require(H(d / name) == h, "Packaged memory differs")
    with gzip.open(d / "surfaces.json.gz", "rb") as f:
        memory = json.load(f)
    vectors = np.load(d / "vectors.f16.npy", mmap_mode="r", allow_pickle=False)
    ids, tiles = memory["target_ids"], memory["tiles"]
    require(
        vectors.shape == (len(ids), 1024) and vectors.dtype == np.float16,
        "Vector table",
    )
    require(
        len(tiles) == len(set(tiles)) and set(tiles) == data.palette().keys(),
        "Wrong shape inventory",
    )
    targets = data.fit_targets()
    first = {}
    n = 0
    for r, (row_id, source, it) in zip(data.train(), memory["rows"], strict=True):
        require(
            r.id == row_id and tuple(tiles[k] for k in source) == r.zh,
            "Wrong source row",
        )
        require(
            tuple(tiles[k] for k in memory["targets"][it]) == r.en,
            "Wrong English image",
        )
        if r.en not in first:
            first[r.en] = it
            require(
                it == len(first) - 1 and ids[it] == row_id, "Wrong first translation ID"
            )
            require(
                np.array_equal(vectors[it], targets[r.id].astype(np.float16)),
                "Different cached vector after declared float16 cast",
            )
        require(first[r.en] == it, "Duplicate target address")
        n += 1
    require(
        n == release["rows"]
        and len(first) == len(ids) == len(memory["targets"]) == release["targets"],
        "Unused address",
    )
    result = dict(
        partition_sha256=PARTITION_SHA,
        memory_index_sha256=MEMORY_SHA,
        implementation_sha256=H(Path(__file__)),
        files=release["files"],
        fit_rows=n,
        fit_tiles=len(tiles),
        distinct_english_images=len(first),
        first_fit_vectors_matching_float16=len(first),
        extra_rows=0,
        reserved_rows=0,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    data.corpus.dump(OUT / "memory.json", result)
    print(json.dumps(result), H(OUT / "memory.json"))


if __name__ == "__main__":
    check()
