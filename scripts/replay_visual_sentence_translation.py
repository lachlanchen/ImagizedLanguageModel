"""Hash-compare the normal CPU PNG CLI with all frozen arms on each domain's first query."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.audit_visual_translation_memory import MEMORY_SHA, MODEL, OUT, checked_json
from scripts.etym import visual_translation_partition as data

ROOT = data.corpus.ROOT
RELEASE = ROOT / "references/evidence/visual_sentence_translation"
COMPARISON = "b2acd2eb53e8569e73cab927e440881ccc6c9c84afbc20ea42cee51dfb283e95"
MODES = {
    "genuine_free": ("genuine", "free"),
    "shuffled_free": ("permuted", "free"),
    "hybrid": ("genuine", "hybrid"),
    "lexical": ("genuine", "lexical"),
    "nearest": ("genuine", "nearest"),
    "exchanged": ("genuine", "hybrid"),
}
require, H = data.require, data.H


def replay(seal):
    freeze = checked_json(RELEASE / "freeze.json", seal)
    require(
        freeze["bindings"][str((MODEL / "comparison.json").relative_to(ROOT))]
        == COMPARISON
        and freeze["bindings"][str((MODEL / "memory/index.json").relative_to(ROOT))]
        == MEMORY_SHA,
        "Different trained release",
    )
    for k, h in freeze["bindings"].items():
        require(H(ROOT / k) == h, "Changed binding " + k)
    for k, h in freeze["files"].items():
        require(H(RELEASE / k) == h, "Changed released file")
    emissions = json.loads((RELEASE / "emissions.json").read_bytes())["cases"]
    sources = list(data.inputs())
    require(len(sources) == len(emissions) == 256, "Incomplete source release")
    for s, r in zip(sources, emissions, strict=True):
        require(
            (r["id"], r["domain"], r["component"], r["source"])
            == (s.id, s.domain, s.component, data.corpus.digest(s.png))
            and r["arms"].keys() == MODES.keys(),
            "Release/source alignment differs",
        )
    reports = []
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with TemporaryDirectory() as tmp, ZipFile(RELEASE / "pixels.zip") as archived:
        p = Path(tmp)
        for domain in ("tatoeba", "kaikki"):
            i = next(i for i, s in enumerate(sources) if s.domain == domain)
            for name, (arm, mode) in MODES.items():
                expected = emissions[i]["arms"][name]
                s = sources[i + 1] if name == "exchanged" else sources[i]
                require(
                    s.domain == domain
                    and (name != "exchanged" or expected["donor_id"] == s.id),
                    "Wrong exchanged source",
                )
                require(
                    s.png == archived.read(data.corpus.digest(s.png) + ".png"),
                    "Archived source changed",
                )
                (p / "source.png").write_bytes(s.png)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.write_visual_translation",
                        "--model",
                        str(MODEL / arm),
                        "--memory",
                        str(MODEL / "memory"),
                        "--mode",
                        mode,
                        "--source",
                        str(p / "source.png"),
                        "--output",
                        str(p / "answer.png"),
                        "--trace",
                        str(p / "trace.json"),
                    ],
                    check=True,
                    env=env,
                    stdout=subprocess.DEVNULL,
                )
                digest = H(p / "answer.png")
                require(
                    digest == expected["png"]
                    and (p / "answer.png").read_bytes()
                    == archived.read(digest + ".png"),
                    "CLI PNG differs: " + name,
                )
                trace = json.loads((p / "trace.json").read_bytes())
                require(
                    trace
                    == dict(
                        mode=mode,
                        **{
                            k: v
                            for k, v in expected.items()
                            if k not in {"png", "donor_id"}
                        },
                    ),
                    "CLI trace differs: " + name,
                )
                reports.append(
                    dict(
                        domain=domain,
                        id=sources[i].id,
                        arm=name,
                        cli_source_id=s.id,
                        source_png_sha256=data.corpus.digest(s.png),
                        answer_png_sha256=digest,
                        stop=trace["stop"],
                        length=trace["length"],
                        trace_sha256=H(p / "trace.json"),
                    )
                )
    result = dict(
        comparison_sha256=COMPARISON,
        freeze_sha256=seal,
        memory_index_sha256=MEMORY_SHA,
        implementation_sha256=H(Path(__file__)),
        files=freeze["files"],
        matched_pngs=len(reports),
        exact_stop_length_and_trace=len(reports),
        cpu_threads=1,
        cases=reports,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    data.corpus.dump(OUT / "cli.json", result)
    print("Verified normal PNG CLI", H(OUT / "cli.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    replay(parser.parse_args().freeze_sha256)
