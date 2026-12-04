"""Verify interlinear pages through the public CLI for the four first paired transitions."""

import argparse
from base64 import b64decode
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lxml import html
from ilm.tla_contextual_reader import encoded, file_sha
from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
MODEL = ROOT / "models/tla_dictionary_reader"
ASSESS = ROOT / "references/evidence/tla_dictionary_reading_assessment"
FREEZE = ROOT / "references/evidence/tla_dictionary_reading/freeze.json"


def publish(freeze_pin, grade_pin):
    if file_sha(FREEZE) != freeze_pin or file_sha(ASSESS / "result.json") != grade_pin:
        raise ValueError("Changed external release")
    record = json.loads((ASSESS / "result.json").read_bytes())
    if record["freeze_sha256"] != freeze_pin or any(
        file_sha(ASSESS / k) != record["files"][k]
        for k in ("specimens.zip", "specimens.json")
    ):
        raise ValueError("Changed source or assessment specimens")
    locs = json.loads((ASSESS / "specimens.json").read_bytes())
    out = MODEL / "examples"
    with TemporaryDirectory(dir=MODEL) as tmp, ZipFile(
        ASSESS / "specimens.zip"
    ) as archive:
        stage = Path(tmp) / "examples"
        stage.mkdir()
        checks = []
        for split, roles in locs.items():
            for role, r in roles.items():
                if r is None:
                    continue
                prefix = f"{split}/first_{role}/"
                line = archive.read(prefix + "source.png")
                stem = split + "_" + role
                src = stage / (stem + ".png")
                src.write_bytes(line)
                output = Path(tmp) / "reading.json"
                page = stage / (stem + ".html")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.read_tla_dictionary",
                        "--source",
                        str(src),
                        "--output",
                        str(output),
                        "--html",
                        str(page),
                    ],
                    check=True,
                    cwd=ROOT,
                )
                result = json.loads(output.read_bytes())
                w = result["words"][r["position"]]
                if (
                    result["source_sha256"] != r["source"]
                    or native.H(line) != r["source"]
                    or any(
                        w[k] != r[k]
                        for k in (
                            "form_sha256",
                            "baseline",
                            "full",
                            "train_distance",
                            "dictionary_distance",
                            "tied_lemmas",
                            "witness_indices",
                        )
                    )
                    or w["dictionary_entries"][0] != r["witness_entries"]
                ):
                    raise ValueError(
                        "Actual command differs from frozen dictionary decision"
                    )
                dom = html.parse(page).getroot()
                images = dom.get_element_by_id(f'word-{w["word"]}').xpath(".//img/@src")
                if any(
                    b64decode(uri.split(",")[1]) != archive.read(prefix + name)
                    for uri, name in zip(
                        images[:2], ("focal.png", "dictionary.png"), strict=True
                    )
                ):
                    raise ValueError(
                        "Focal or dictionary image differs from authenticated specimen"
                    )
                checks.append(
                    dict(
                        split=split,
                        role=role,
                        id=r["id"],
                        gold=r["gold"],
                        in_fit=r["gold_in_fit"],
                        baseline=w["baseline"],
                        full=w["full"],
                        lemma_name=w["dictionary_entries"][0][0]["name"],
                        source=src.name,
                        page=page.name,
                        slot=w["word"],
                        page_sha256=file_sha(page),
                        focal_sha256=r["focal_png"],
                        dictionary_sha256=r["witness_png_sha256"],
                    )
                )
        (stage / "replay.json").write_bytes(
            encoded(dict(freeze=freeze_pin, assessment=grade_pin, examples=checks))
            + b"\n"
        )
        note = [
            "# Reading a word beside its dictionary spelling",
            "",
            "The linked rows show the first gain and first loss against the fitted nearest-spelling reader, in publisher order within each previously studied split. Each page includes the complete pictured line and the actual dictionary spelling and record used for the suggestion. The edition ID in this table came from the separately joined annotation.",
            "",
            "| Source word | Change | Training suggestion | Dictionary suggestion | Edition ID |",
            "|---|---|---:|---:|---:|",
        ]
        for c in checks:
            note.append(
                f"| [{c['id']}]({c['page']}#word-{c['slot']}) | {c['role'].capitalize()} | {c['baseline']} | {c['full']} | {c['gold']} |"
            )
        note += [
            "",
            "Run this command from the repository root to reproduce the first page.",
            "",
            "```sh",
            f"python -m scripts.read_tla_dictionary --source models/tla_dictionary_reader/examples/{checks[0]['source']} --output reading.json --html reading.html",
            "```",
            "",
            "Pictured sources and dictionary records derive from the Thesaurus Linguae Aegyptiae and the contributing academies under CC BY-SA 4.0. A German gloss belongs to its dictionary entry. [Source and license](../../../references/tla_dictionary_spelling_result.md) · [Native replay](replay.json)",
            "",
        ]
        (stage / "README.md").write_text("\n".join(note), encoding="utf-8")
        if out.exists():
            if {p.name: file_sha(p) for p in out.iterdir()} != {
                p.name: file_sha(p) for p in stage.iterdir()
            }:
                raise ValueError("Existing examples differ")
        else:
            stage.rename(out)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--assessment-sha256", required=True)
    a = parser.parse_args()
    for r in publish(a.native_sha256, a.assessment_sha256):
        print(r["id"], r["role"])
