"""Package the optical FIT rows and semantic target vectors for independent inference."""

import argparse
import fcntl
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.freeze_visual_usage import digest, save
from scripts.write_visual_usage import ROOT

DEST = ROOT / "models/visual_translation_writer/memory"
PARTITION = ROOT / "references/evidence/visual_translation_partition/partition.json"
PROTOCOL = ROOT / "references/visual_translation_memory_protocol.md"


def collect(rows, get_vector):
    tiles = {}
    row_list, target_ids, targets, vectors = [], [], [], []
    target_indices = {}
    for row in rows:
        source = [tiles.setdefault(k, len(tiles)) for k in row.zh]
        target = tuple(tiles.setdefault(k, len(tiles)) for k in row.en)
        if not source or not target:
            raise ValueError("Empty FIT translation")
        if target not in target_indices:
            target_indices[target] = len(targets)
            target_ids.append(row.id)
            targets.append(target)
            vec = get_vector(row.id)
            if vec.shape != (1024,) or not np.isclose(
                np.linalg.norm(vec), 1, atol=1e-4
            ):
                raise ValueError("Invalid FIT teacher target")
            vectors.append(vec.astype(np.float16))
        row_list.append([row.id, source, target_indices[target]])
    if len(row_list) != len({r[0] for r in row_list}):
        raise ValueError("Duplicate FIT row")
    return dict(
        tiles=list(tiles), rows=row_list, targets=targets, target_ids=target_ids
    ), np.stack(vectors)


def prepare(partition_sha):
    from scripts.etym import visual_translation_partition as corpus

    if digest(PARTITION) != partition_sha:
        raise ValueError("Partition binding changed")
    pins = {
        str(p.relative_to(ROOT)): digest(p)
        for p in (PARTITION, PROTOCOL, Path(__file__), Path(corpus.__file__))
    }
    if not DEST.exists():
        targets = corpus.fit_targets()
        surfaces, array = collect(corpus.train(), targets.__getitem__)
        DEST.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            d = Path(tmp) / "memory"
            d.mkdir()
            with gzip.GzipFile(str(d / "surfaces.json.gz"), "wb", mtime=0) as f:
                f.write(json.dumps(surfaces, separators=(",", ":")).encode())
            np.save(d / "vectors.f16.npy", array, allow_pickle=False)
            files = {
                name: digest(d / name)
                for name in ("surfaces.json.gz", "vectors.f16.npy")
            }
            save(
                d / "index.json",
                dict(
                    bindings=pins,
                    files=files,
                    rows=len(surfaces["rows"]),
                    targets=len(array),
                    dim=array.shape[1],
                    bytes=sum((d / n).stat().st_size for n in files),
                ),
            )
            d.rename(DEST)
    receipt = json.loads((DEST / "index.json").read_bytes())
    if receipt["bindings"] != pins or any(
        digest(DEST / p) != h for p, h in receipt["files"].items()
    ):
        raise ValueError("Conflicting existing index")
    print(digest(DEST / "index.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partition-sha256", required=True)
    a = p.parse_args()
    work = ROOT / "artifacts/visual_translation_memory"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(a.partition_sha256)
