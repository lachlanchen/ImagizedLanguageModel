"""Fit and freeze the registered CPU lexical baseline using only the published TRAIN API."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time

from scripts.duan_passage_cpu import use_cpu_package

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models/kaikki_lexical_sense"
WORK = ROOT / "artifacts/kaikki_lexical_sense"
PROTOCOL = ROOT / "references/kaikki_lexical_sense_protocol.md"
REG_HASH = "dda55236f3dd28710e627aff34e3de5ee6368d763e292849669ae6afe340c3b7"


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def bindings(source, core, release_sha):
    if digest(PROTOCOL) != REG_HASH or digest(source.RECEIPT) != release_sha:
        raise ValueError("Changed model registration or source release")
    release = json.loads(source.RECEIPT.read_bytes())
    files = {
        Path(source.__file__): release["builder_sha256"],
        source.REG: release["protocol_sha256"],
        Path(source.native.__file__): release["renderer_sha256"],
        **{
            source.PUBLIC / n: release["files"][n]
            for n in ("train.jsonl.gz", "characters.json")
        },
    }
    if release["enough_dev"] is not True or any(
        digest(p) != h for p, h in files.items()
    ):
        raise ValueError("Unqualified or changed dictionary release")
    files.update(
        {
            p: digest(p)
            for p in (
                Path(core.__file__),
                Path(__file__),
                ROOT / "scripts/duan_passage_cpu.py",
                PROTOCOL,
                source.RECEIPT,
            )
        }
    )
    return {str(p.relative_to(ROOT)): h for p, h in files.items()}, release


def fit(stage, source, core, pins, release):
    import numpy as np
    import scipy

    cpu = process_time()
    start = monotonic()
    seen = sha256()
    # This replay sample is the first authentic training row. It is not graded.
    sample = {}

    def rows():
        for r in source.train():
            seen.update(r["id"].encode("ascii") + b"\n")
            if not sample:
                sample.update(r)
            yield r

    model, receipt = core.Baseline.fit(rows())
    expected = release["counts"]["train"]
    if (
        receipt["rows"] != expected["links"]
        or receipt["with_translation"] != expected["translations"]
    ):
        raise ValueError("Incomplete training links or translations")
    saved_at = monotonic()
    checkpoint = stage / "baseline.pkl"
    with checkpoint.open("wb") as f:
        pickle.dump(model, f, protocol=5)
    keys = sample["example"]
    one = [sample["gloss"]]
    before = model.scores(keys, one)
    del model
    restored = core.Baseline.load(checkpoint)
    if before != restored.scores(keys, one):
        raise ValueError("Checkpoint does not reproduce its training strip score")
    receipt.update(
        model_sha256=digest(checkpoint),
        model_bytes=checkpoint.stat().st_size,
        bindings=pins,
        physical_inputs="Chinese example ink and offered English definition ink, blank delimited. No additional headword or translated input at inference.",
        train_id_stream_sha256=seen.hexdigest(),
        cpu_seconds=process_time() - cpu,
        wall_seconds=monotonic() - start,
        serialization_restore_seconds=monotonic() - saved_at,
        training_restore_id=sample["id"],
        training_restore_score=before[0],
        affinity=sorted(os.sched_getaffinity(0)),
        address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    (stage / "fit.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


def main(release_sha):
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Assign exactly one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    use_cpu_package()
    from ilm.visual_lm import kaikki_lexical as core
    from scripts.etym import prepare_kaikki_chinese_senses as source

    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins, release = bindings(source, core, release_sha)
        if not DEST.exists():
            with TemporaryDirectory(dir=DEST.parent) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                fit(stage, source, core, pins, release)
                stage.rename(DEST)
        receipt = json.loads((DEST / "fit.json").read_bytes())
        if receipt["bindings"] != pins or receipt["model_sha256"] != digest(
            DEST / "baseline.pkl"
        ):
            raise ValueError("Existing fitted state differs from the bound inputs")
        print(
            "Verified checkpoint",
            receipt["model_sha256"],
            "fit receipt",
            digest(DEST / "fit.json"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-sha256", required=True)
    main(parser.parse_args().preparation_sha256)
