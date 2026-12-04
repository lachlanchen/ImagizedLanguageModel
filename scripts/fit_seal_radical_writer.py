"""Fit the registered Shuowen template counts from authenticated training entries."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from ilm.seal_radical_writer import VARIABLE, Writer, template
from scripts.etym import shuowen_seal_gloss_data as data


DATA = Path("references/evidence/shuowen_seal_gloss_data")
RESERVATION = Path("references/evidence/seal_radical_assessment/reservation.json")
MODEL = Path("models/seal_radical_writer")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main():
    if MODEL.exists():
        raise FileExistsError(MODEL)
    start, cpu = perf_counter(), process_time()
    pins = {
        RESERVATION: "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98",
        DATA / "preparation.json": "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5",
        DATA / "fit.jsonl.gz": "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3",
    }
    if any(digest(path) != expected for path, expected in pins.items()):
        raise ValueError("Training data or reservation changed")
    rows = []
    with data.crop_archive() as original:
        for row in data.train():
            if sha256(original(row["id"])).hexdigest() != row["source"]:
                raise ValueError("Training photograph changed")
            rows.append({key: row[key] for key in ("id", "radical", "gloss")})
    writer = Writer(rows)
    q = (writer.denominators - 8) / len(rows)
    mass = writer.distribution(q)
    if len(rows) != 5626 or abs(mass.sum() - 1) > 1e-10 or np.min(mass) <= 0:
        raise ValueError("Incomplete distribution")
    counts = dict(entries=len(rows), radicals=len(writer.radicals), templates=len(writer.templates),
                  observed_pairs=len(writer.observed), slotted_templates=len(writer.slotted),
                  slotted_entries=sum(VARIABLE in template(r["radical"], r["gloss"]) for r in rows),
                  training_glosses=len(set(writer.training.values())), possible_glosses=len(writer.surfaces))
    paths = [*pins, "references/seal_radical_writer_protocol.md", "references/seal_radical_assessment_protocol.md",
             "ilm/seal_radical_writer.py", "scripts/fit_seal_radical_writer.py"]
    with TemporaryDirectory(dir=MODEL.parent) as tmp:
        root = Path(tmp) / MODEL.name
        root.mkdir()
        bank = root / "clauses.json.gz"
        bank.write_bytes(gzip.compress(encoded(rows), mtime=0))
        fit = dict(format="shuowen-radical-writer-v1", counts=counts, files={bank.name: digest(bank)},
                   bindings={str(p): digest(p) for p in paths}, wall_seconds=perf_counter()-start,
                   cpu_seconds=process_time()-cpu)
        (root / "fit.json").write_bytes(encoded(fit) + b"\n")
        restored = Writer.load(root)
        if not np.array_equal(restored.distribution(q), mass):
            raise ValueError("Restored writer differs")
        root.rename(MODEL)
    print(counts, digest(MODEL / "fit.json"))


if __name__ == "__main__":
    main()
