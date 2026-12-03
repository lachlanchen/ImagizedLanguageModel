"""Replay the restored PNG CLI on the band and the first multiword proposal and its edit."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import subprocess
import sys

from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.etym.prepare_opening_choice import records
from scripts.fit_coordination_endpoint import OUT, MODEL, ROOT, resources


def main():
    resources()
    freeze = read(OUT / "freeze.json")
    require(
        sha(MODEL) == freeze["model_sha256"]
        and sha(OUT / "answers.zip") == freeze["files"]["answers.zip"]
        and sha(OUT / "emissions.jsonl.gz") == freeze["files"]["emissions.jsonl.gz"],
        "Changed release",
    )
    samples = OUT / "examples"
    samples.mkdir(exist_ok=True)
    first = next(
        (
            r
            for r in records(OUT / "emissions.jsonl.gz")
            if r["original"]["plan"] and r["original"]["plan"][2] >= 2
        ),
        None,
    )
    cases = [("band", "band/33075", freeze["band"])]
    if first:
        cases.extend(
            (side, first["id"], first[side]) for side in ("original", "changed")
        )
    checks = []
    with TemporaryDirectory() as td, ZipFile(OUT / "answers.zip") as z:
        for side, sid, case in cases:
            source = samples / f"{side}-source.png"
            source.write_bytes(z.read(case["source"] + ".png"))
            require(sha(source) == case["source"], "Changed source")
            for arm, reference in case["arms"].items():
                output = Path(td) / f"{side}-{arm}.png"
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.write_coordination_endpoint",
                    str(source),
                    str(output),
                ]
                if arm != "learned":
                    cmd.extend(("--arm", arm))
                subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                actual = output.read_bytes()
                require(
                    actual == z.read(reference + ".png")
                    and sha256(actual).hexdigest() == reference,
                    "Restored CLI differs from frozen writer",
                )
                (samples / output.name).write_bytes(actual)
                checks.append(
                    dict(
                        side=side,
                        id=sid,
                        arm=arm,
                        source=case["source"],
                        answer=reference,
                    )
                )
    result = dict(
        freeze_sha256=sha(OUT / "freeze.json"),
        weights=sha(MODEL),
        checks=checks,
        cli_sha256=sha(ROOT / "scripts/write_coordination_endpoint.py"),
        script_sha256=sha(Path(__file__)),
        attribution=freeze["attribution"],
        resources=resources(),
    )
    save(OUT / "cli_replay.json", result)
    print(len(checks), "native CLI byte matches", flush=True)


if __name__ == "__main__":
    main()
