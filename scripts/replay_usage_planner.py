"""Reproduce frozen word planner replies, trace and CLI from public input PNGs on CPU."""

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

from PIL import Image

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/visual_usage_planner"
SOURCE = ROOT / "references/evidence/kaikki_word_plan_inputs/sources.json"
ORIGINAL = ROOT / "references/evidence/visual_usage_writer/pixels.zip"
MODEL = ROOT / "models/visual_usage_planner"
OUT = ROOT / "references/evidence/visual_usage_planner_replay/replay.json"
SOURCE_SHA = "406ac804a9e927656fbeb46ae249b10b60f1dfe153478f21617d00e34cda3c0a"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def image_bytes(z, key):
    b = z.read(key + ".png")
    check(sha256(b).hexdigest() == key, "Different PNG archive member")
    return b


def keys(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.size == (1, 32) and im.mode == "L" and im.getextrema() == (255, 255):
            return ()
        return data.read_strip(im)


def picture(seq, palette):
    im = data.strip(seq, palette) if seq else Image.new("L", (1, 32), 255)
    b = BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def trace_json(trace):
    return json.loads(json.dumps(trace))


def cli_check(folder, head, usage, mode, wanted):
    head_file, usage_file = folder / "head.png", folder / "usage.png"
    saved, trace = folder / "reply.png", folder / "trace.json"
    head_file.write_bytes(head)
    usage_file.write_bytes(usage)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.write_usage_planner",
            "--head",
            str(head_file),
            "--example",
            str(usage_file),
            "--output",
            str(saved),
            "--mode",
            mode,
            "--trace",
            str(trace),
        ],
        check=True,
        cwd=ROOT,
    )
    check(data.native.hashfile(saved) == wanted["png"], "Public CLI byte mismatch")
    check(
        read(trace)
        == {"mode": mode, **{k: v for k, v in wanted.items() if k != "png"}},
        "Public CLI trace mismatch",
    )


def replay(expected_freeze):
    seal_path = PUBLIC / "freeze.json"
    check(
        data.native.hashfile(seal_path) == expected_freeze, "Different planner release"
    )
    seal = read(seal_path)
    for bindings, base in ((seal["files"], PUBLIC), (seal["bindings"], ROOT)):
        for name, h in bindings.items():
            check(
                data.native.hashfile(base / name) == h,
                f"Different release input {name}",
            )
    check(data.native.hashfile(SOURCE) == SOURCE_SHA, "Different source-only roster")
    fit = read(MODEL / "fit.json")
    checkpoint = MODEL / "planner.joblib"
    check(
        data.native.hashfile(checkpoint) == fit["checkpoint_sha256"],
        "Different planner checkpoint",
    )
    roster = read(SOURCE)
    check(
        data.native.hashfile(ORIGINAL) == roster["pixels_sha256"],
        "Different original archive",
    )
    # Load executable checkpoint only after its producer's externally supplied seal matches.
    from ilm.visual_lm.usage_planner import Planner

    writer = Planner.load(checkpoint)
    train_glosses = {r["gloss"] for r in data.train()}
    check(set(writer.glosses) == train_glosses, "TRAIN gloss inventory differs")
    all_cases = read(PUBLIC / "emissions.json")["cases"]
    check(len(all_cases) == seal["heads"] == 204, "Incomplete cohort")
    arms = Counter()
    cli_rows = []
    replayed = sha256()
    n_queries = 0
    with ZipFile(ORIGINAL) as original, ZipFile(
        PUBLIC / "pixels.zip"
    ) as outputs, TemporaryDirectory() as tmp:
        for i, (c, fr) in enumerate(zip(roster["cases"], all_cases, strict=True)):
            check(
                (c["id"], c["head"]) == (fr["id"], fr["head"]), "Different source head"
            )
            head = image_bytes(original, c["head"])
            check(head == image_bytes(outputs, fr["head"]), "Copied head PNG differs")
            pair = []
            for q, f in zip(c["examples"], fr["examples"], strict=True):
                check((q["id"], q["png"]) == (f["id"], f["png"]), "Different usage")
                usage = image_bytes(original, q["png"])
                check(
                    usage == image_bytes(outputs, f["png"]), "Copied usage PNG differs"
                )
                plan, ret, trace = writer.native(head, usage)
                p, s = trace["prefix_tiles"], trace["suffix_tiles"]
                frame = writer.frames[trace["frame_id"]]
                check(
                    (p, s) == tuple(map(len, frame))
                    and plan == frame[0] + tuple(trace["anchor"]) + frame[1],
                    "Frame trace differs",
                )
                for mode, seq in (("planned", plan), ("retrieval", ret)):
                    actual = picture(seq, writer.ink)
                    expected = f["arms"][mode]
                    check(
                        actual == image_bytes(outputs, expected["png"])
                        and keys(actual) == seq,
                        "Restored reply differs",
                    )
                    fields = dict(
                        png=sha256(actual).hexdigest(),
                        length=len(seq),
                        stop="eos",
                        verbatim_train=seq in train_glosses,
                    )
                    if mode == "planned":
                        fields.update(trace_json(trace))
                        pair.append(fields)
                    check(fields == expected, "Changed planned/retrieval trace")
                    if i == 0:
                        cli_check(Path(tmp), head, usage, mode, fields)
                        cli_rows.append(
                            dict(usage_id=q["id"], mode=mode, png=fields["png"])
                        )
                    arms[mode] += 1
                prior = q["prior"]
                before = image_bytes(original, prior["png"])
                check(
                    before == image_bytes(outputs, f["arms"]["prior"]["png"]),
                    "Prior image changed",
                )
                check(
                    f["arms"]["prior"]
                    == {**prior, "verbatim_train": keys(before) in train_glosses},
                    "Prior status changed",
                )
                arms["prior"] += 1
                n_queries += 1
                replayed.update(
                    data.native.line(
                        [
                            q["id"],
                            *(
                                f["arms"][k]["png"]
                                for k in ("planned", "retrieval", "prior", "exchanged")
                            ),
                        ]
                    )
                )
            for j, f in enumerate(fr["examples"]):
                other = 1 - j
                check(
                    f["arms"]["exchanged"]
                    == {**pair[other], "donor_id": c["examples"][other]["id"]},
                    "Exchanged donor differs",
                )
                arms["exchanged"] += 1
    result = dict(
        freeze_sha256=expected_freeze,
        checkpoint_sha256=fit["checkpoint_sha256"],
        projection_sha256=SOURCE_SHA,
        source_zip_sha256=roster["pixels_sha256"],
        code_sha256=data.native.hashfile(Path(__file__)),
        heads=len(all_cases),
        queries=n_queries,
        arms=dict(arms),
        normal_cli=cli_rows,
        train_gloss_images=len(train_glosses),
        arm_png_digest_in_source_order=replayed.hexdigest(),
        scope="Reused DEV inputs with known prior outcomes. TRAIN checked for exact output membership. CPU restoration and native byte replay; no attachment or semantic ballots opened.",
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    replay(parser.parse_args().freeze_sha256)
