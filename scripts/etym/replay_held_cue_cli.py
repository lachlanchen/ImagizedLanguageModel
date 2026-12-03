"""Restore both cue writers through their public CPU CLI on a fixed source-only DEV pair."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
EVIDENCE = ROOT / "references/evidence/visual_cue_writer"
SOURCE = ROOT / "references/evidence/kaikki_word_plan_inputs/sources.json"
SEAL = "a8ecde646c81e37d418b24d7214d06a307b112271809e74ec9b4368df2225eb5"
PREFIX = "matched-cue-cli-source-replay-v1|"
OUT = ROOT / "references/evidence/matched_cue_writer_audit/held_cli.json"


def check(value, reason):
    if not value:
        raise ValueError(reason)


def native(raw):
    with Image.open(BytesIO(raw)) as im:
        check(im.format == "PNG", "Bad image format")
        return data.read_strip(im)


def run():
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and len(os.sched_getaffinity(0)) == 1,
        "Use a single CPU with CUDA hidden",
    )
    check(data.native.hashfile(EVIDENCE / "freeze.json") == SEAL, "Changed freeze")
    freeze = json.loads((EVIDENCE / "freeze.json").read_bytes())
    for paths, base in [(freeze["bindings"], ROOT), (freeze["files"], EVIDENCE)]:
        for name, h in paths.items():
            check(
                data.native.hashfile(base / name) == h, "Changed bound artifact " + name
            )
    sources = json.loads(SOURCE.read_bytes())["cases"]
    check(
        len({c["id"] for c in sources}) == len(sources) == 204,
        "Incomplete source projection",
    )
    case = min(
        sources, key=lambda c: (sha256((PREFIX + c["id"]).encode()).digest(), c["id"])
    )
    index = sources.index(case)
    reference = json.loads((EVIDENCE / "emissions.json").read_bytes())["cases"][index]
    check(
        (case["id"], case["head"]) == (reference["id"], reference["head"]),
        "Head source differs",
    )
    check(len(case["examples"]) == 2, "Expected paired source")
    replays = []
    source_keys = {}
    with ZipFile(EVIDENCE / "pixels.zip") as pix, TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def raw(key):
            data = pix.read(key + ".png")
            check(sha256(data).hexdigest() == key, "Changed PNG")
            return data

        head = raw(case["head"])
        source_keys["head"] = native(head)
        (tmp / "head.png").write_bytes(head)
        for item, archived in zip(case["examples"], reference["examples"], strict=True):
            check(
                (item["id"], item["png"]) == (archived["id"], archived["png"]),
                "Usage source differs",
            )
            usage = raw(item["png"])
            source_keys[item["id"]] = native(usage)
            (tmp / "usage.png").write_bytes(usage)
            for field, arm in (("true_cue", "genuine"), ("swapped_cue", "exchanged")):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.write_visual_cue",
                        "--model",
                        str(ROOT / "models/visual_cue_writer" / arm),
                        "--head",
                        str(tmp / "head.png"),
                        "--example",
                        str(tmp / "usage.png"),
                        "--output",
                        str(tmp / "answer.png"),
                        "--trace",
                        str(tmp / "trace.json"),
                    ],
                    cwd=ROOT,
                    check=True,
                )
                out = (tmp / "answer.png").read_bytes()
                trace = json.loads((tmp / "trace.json").read_bytes())
                f = archived["arms"][field]
                check(out == raw(f["png"]), "Output bytes differ")
                check(
                    trace
                    == {k: f[k] for k in ("stop", "length")}
                    | archived["cue_traces"][field],
                    "CLI trace differs",
                )
                if trace["length"]:
                    check(
                        len(native(out)) == trace["length"],
                        "Optical output length differs",
                    )
                else:
                    with Image.open(BytesIO(out)) as im:
                        check(
                            im.size == (1, 32)
                            and im.mode == "L"
                            and im.getextrema() == (255, 255),
                            "Bad empty raster",
                        )
                replays.append(
                    dict(
                        usage_id=item["id"],
                        source_png=item["png"],
                        arm=field,
                        output_png=f["png"],
                        stop=trace["stop"],
                        length=trace["length"],
                        cue_index=trace["cue_index"],
                        exact_full_trace=True,
                    )
                )
    import gzip

    with gzip.open(ROOT / "models/visual_cue_writer/genuine/ink.bin.gz", "rb") as known:
        train_ink = {sha256(b).hexdigest() for b in iter(lambda: known.read(1024), b"")}
    coverage = {
        name: dict(
            tiles=len(keys),
            train_unseen_positions=sum(k not in train_ink for k in keys),
            train_unseen_shapes=len(set(keys) - train_ink),
        )
        for name, keys in source_keys.items()
    }
    result = dict(
        freeze_sha256=SEAL,
        files=freeze["files"],
        bound_files_checked=len(freeze["bindings"]),
        audit_sha256=data.native.hashfile(Path(__file__)),
        sample_rule="Lowest SHA-256 of UTF-8 "
        + PREFIX
        + " followed by the stable head ID; tie by ID. Both native usages.",
        source_index=index,
        head_id=case["id"],
        head_png=case["head"],
        native_source=coverage,
        replays=replays,
        scope="Public CPU CLI replay on four frozen outputs. All comparisons used only source and emission data. No meaning judgments.",
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print("Verified sampled DEV CLI", len(replays), data.native.hashfile(OUT))


if __name__ == "__main__":
    run()
