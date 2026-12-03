"""Replay every emitted answer from its frozen native inputs, plus one CLI example."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from PIL import Image
from scripts import write_historical_passage as cli, write_duan_program as prior_cli
from scripts.etym.prepare_duan_commentary import hashfile
from scripts.write_duan_glyph import png


def replay(release, freeze_sha):
    if hashfile(release / "freeze.json") != freeze_sha:
        raise ValueError("Incorrect freeze")
    seal = json.loads((release / "freeze.json").read_bytes())
    for n, h in seal["files"].items():
        if hashfile(release / n) != h:
            raise ValueError("Changed artifact " + n)
    if (
        hashfile(cli.MODEL) != seal["model_sha256"]
        or hashfile(prior_cli.MODEL)
        != seal["bindings"][str(prior_cli.MODEL.relative_to(cli.ROOT))]
    ):
        raise ValueError("Changed checkpoint")
    em = json.loads((release / "emissions.json").read_bytes())
    m = cli.restore()
    prior = prior_cli.restore()
    cases = em["cases"]
    counts = Counter()
    with ZipFile(release / "pixels.zip") as z, TemporaryDirectory() as tmp:
        for name in z.namelist():
            if name != sha256(z.read(name)).hexdigest() + ".png":
                raise ValueError("Incorrect archive member digest")

        def raw(h):
            return z.read(h + ".png")

        def im(h):
            with Image.open(BytesIO(raw(h))) as pic:
                return pic.copy()

        for i, row in enumerate(cases):
            donor = cases[(i + 1) % len(cases)]
            if row["donor_id"] != donor["id"] or row["donor_page"] != donor["page"]:
                raise ValueError("Invalid source exchange")
            head, lemma, field = [im(row[k]) for k in ("head", "source", "field")]
            for arm, t in row["arms"].items():
                meta = donor if arm == "exchanged" else row
                if arm == "prior":
                    out, tr = prior_cli.write(prior, lemma, field)
                else:
                    out, tr = cli.write(m, head, lemma, im(meta["page"]), arm)
                    tr["witness"] = cli.attribute(tr, meta, raw(meta["page"]))
                if png(out) != raw(t["png"]) or any(
                    json.loads(json.dumps(val)) != t[k] for k, val in tr.items()
                ):
                    raise ValueError(f"Replay mismatch: {row['id']} {arm}")
                counts[arm] += 1
        example = next((r for r in cases if r["units"]), cases[0])
        work = Path(tmp)
        for name in ("head", "source", "page"):
            (work / (name + ".png")).write_bytes(raw(example[name]))
        (work / "witness.json").write_text(
            json.dumps(
                {k: example[k] for k in ("units", "edition", "id", "headword", "page")}
            )
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_historical_passage",
                "--head",
                str(work / "head.png"),
                "--lemma",
                str(work / "source.png"),
                "--page",
                str(work / "page.png"),
                "--witness",
                str(work / "witness.json"),
                "--output",
                str(work / "answer.png"),
                "--trace",
                str(work / "trace.json"),
            ],
            cwd=cli.ROOT,
            check=True,
        )
        t = example["arms"]["learned"]
        tr = json.loads((work / "trace.json").read_bytes())
        if (work / "answer.png").read_bytes() != raw(t["png"]) or any(
            t[k] != v for k, v in tr.items()
        ):
            raise ValueError("Public command failed to reproduce answer and trace")
        return dict(
            freeze_sha256=freeze_sha,
            checked_pngs=len(z.namelist()),
            replayed=dict(counts),
            first_nonempty_source_cli=example["id"],
            answer_png_sha256=t["png"],
            replay_script_sha256=hashfile(Path(__file__)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(replay(args.release, args.freeze_sha256), indent=2) + "\n"
    )
