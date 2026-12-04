"""Replay the prospectively selected first correct and incorrect readings on each split."""

import argparse
import base64
from html import escape
import json
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lxml import html

from scripts.account_tla_open_form_qwen import ASSESS, PUBLIC, data, load
from scripts.freeze_tla_open_form_reading import ROOT

OUT = ROOT / "models/tla_open_spelling_reader/examples/unseen"


def publish(native_sha, grade_sha):
    frozen = load(PUBLIC / "freeze.json", native_sha)
    grades = load(ASSESS / "result.json", grade_sha)
    if (
        grades["freeze_sha256"] != native_sha
        or data.file_hash(PUBLIC / "pixels.zip") != frozen["files"]["pixels.zip"]
    ):
        raise ValueError("Changed primary release")
    expected = load(ASSESS / "specimens.json", grades["files"]["specimens.json"])
    if data.file_hash(ASSESS / "scores.jsonl.gz") != grades["files"]["scores.jsonl.gz"]:
        raise ValueError("Changed word assessment")
    lookup = {r["id"]: r for r in data.records(ASSESS / "scores.jsonl.gz")}
    index = []
    with TemporaryDirectory() as tmp, ZipFile(PUBLIC / "pixels.zip") as images:
        staging = Path(tmp)
        for split, chosen in expected.items():
            name = split + ".emissions.jsonl.gz"
            if data.file_hash(PUBLIC / name) != frozen["files"][name]:
                raise ValueError("Changed word predictions")
            by_line = {r["id"]: r for r in data.records(PUBLIC / name)}
            for role in ("correct", "incorrect"):
                if not chosen.get(role):
                    continue
                ident = chosen[role]["word_id"]
                score = lookup[ident]
                case = by_line[score["line_id"]]
                raw = images.read(case["source"] + ".png")
                src = staging / f"{split}_{role}.png"
                src.write_bytes(raw)
                restored = staging / "restored.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.read_tla_open_spelling",
                        "--model",
                        str(OUT.parents[1]),
                        "--source",
                        str(src),
                        "--mode",
                        "ordered",
                        "--output",
                        str(restored),
                    ],
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                )
                words = json.loads(restored.read_bytes())["words"]
                if words != [w["arms"]["backoff"] for w in case["words"]]:
                    raise ValueError("Standalone native readings differ from release")
                page = src.with_suffix(".html")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.explain_tla_open_form",
                        "--source",
                        str(src),
                        "--output",
                        str(page),
                    ],
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                )
                tree = html.parse(page)
                node = tree.getroot().get_element_by_id("word-" + str(score["word"]))
                crop = base64.b64decode(
                    node.xpath("./td[1]/img/@src")[0].split(",", 1)[1]
                )
                if data.H(crop) != score["focal_png"]:
                    raise ValueError("HTML changed the pictured focal word")
                word = words[score["position"]]
                if word["status"] != "open_spelling" or (
                    word["predicted"]["lemma_id"] == score["gold"]["lemma_id"]
                ) != (role == "correct"):
                    raise ValueError("Wrong selected outcome")
                index.append(
                    dict(
                        split=split,
                        role=role,
                        id=ident,
                        gold=score["gold"],
                        line=score["line_id"],
                        source=data.H(raw),
                        focal=score["focal_png"],
                        select=word["predicted"],
                        lemma_probability=word["confidence"]["lemma_id"],
                        dictionary=word["dictionary"],
                        png=src.name,
                        page=page.name,
                        anchor="word-" + str(score["word"]),
                        page_sha256=data.file_hash(page),
                    )
                )
        receipt = dict(native=native_sha, assessment=grade_sha, examples=index)
        (staging / "replay.json").write_bytes(data.dump(receipt) + b"\n")
        lines = [
            "# Reading a new Egyptian spelling",
            "",
            "Each page displays the original pictured line, every native word, the predicted lexical and grammatical fields, German dictionary wording when available, and the leading lemma probabilities. Follow the linked focal word to see the first correct or incorrect unseen spelling in each split’s publisher order. Each line was rerun through the public CPU reader and the interlinear renderer.",
            "",
            "| Source and focal word | Reading | Predicted lemma | Edition lemma | Model probability |",
            "|---|---|---:|---:|---:|",
        ]
        for r in index:
            lines.append(
                f"| [{r['id']}]({r['page']}#{r['anchor']}) | {r['role'].capitalize()} | {escape(str(r['select']['lemma_id']))} | {escape(str(r['gold']['lemma_id']))} | {r['lemma_probability']:.1%} |"
            )
        lines.extend(
            [
                "",
                "The probabilities are model estimates. Each dictionary entry belongs to the predicted lemma and can contain multiple editorial wordings. The Egyptian word and sentence images derive from the Earlier and Late Egyptian premium editions of the Thesaurus Linguae Aegyptiae, CC BY-SA 4.0. [Contributors and source editions](../../../../references/tla_open_form_data_result.md) · [Native replay](replay.json)",
                "",
                "From the repository root, run the following command to reproduce the first listed page with Python, the model dependencies and lxml.",
                "",
                "```sh",
                f"python -m scripts.explain_tla_open_form --source models/tla_open_spelling_reader/examples/unseen/{index[0]['png']} --output reading.html",
                "```",
                "",
            ]
        )
        (staging / "README.md").write_text("\n".join(lines))
        files = [p for p in staging.iterdir() if p.name != "restored.json"]
        OUT.mkdir(parents=True, exist_ok=True)
        for p in files:
            if (OUT / p.name).exists() and (
                OUT / p.name
            ).read_bytes() != p.read_bytes():
                raise ValueError("Existing example differs: " + p.name)
        for p in files:
            (OUT / p.name).write_bytes(p.read_bytes())
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--assessment-sha256", required=True)
    args = parser.parse_args()
    print(
        [
            (r["id"], r["role"])
            for r in publish(args.native_sha256, args.assessment_sha256)
        ]
    )
