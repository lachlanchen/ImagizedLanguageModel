"""Replay the first gain and loss against literal stripping through the public CLI."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data


HERE = data.ROOT / "models/pictured_head_analysis/examples"
ASSESS = data.PUBLIC.with_name("derivative_head_assessment")
RELEASE = data.PUBLIC.with_name("derivative_head_only")
STRIPS = data.PUBLIC.with_name("derivative_head_replay")
RESULT = "3b0f6a1d29f4919fc6b4aec48677abc18800a67b24601fffd1a6bfdcfa5847e5"


def replay():
    grade = data.read(ASSESS / "result.json", RESULT)
    rows = list(data.records(ASSESS / "rows.jsonl.gz", grade["rows_sha256"]))
    inputs = {s["id"]: s for split in data.SPLITS for s in data.inputs(split)}
    heads = {s["head"] for s in inputs.values()}
    summaries = []
    with TemporaryDirectory(dir=HERE.parent) as td, ZipFile(RELEASE / "heads.zip") as crops, ZipFile(STRIPS / "images.zip") as outputs:
        stage = Path(td)
        for split in data.SPLITS:
            for label, hit in (("gain", True), ("loss", False)):
                r = next(x for x in rows if x["clean"] and x["split"] == split
                         and x["arms"]["joint"]["exact"] == hit and x["arms"]["literal"]["exact"] != hit)
                key = r["id"]
                pred = r["arms"]["joint"]
                data.check(pred["base"] not in heads, "Base lookup intersects protected head definitions")
                source = crops.read(r["head_png"] + ".png")
                data.check(data.digest(source) == r["head_png"], "Changed source")
                query = stage / "query.png"
                query.write_bytes(source)
                case = stage / (split + "-" + label)
                subprocess.run([sys.executable, "-m", "scripts.define_from_head", str(query),
                                "--arm", "joint", "--out-dir", str(case)], check=True, stdout=subprocess.DEVNULL)
                trace = json.loads((case / "analysis.json").read_bytes())
                present = inputs[key]
                authentic = ink.source(*(present[k] for k in ink.FIELDS))
                data.check(data.digest(authentic) == r["source"], "Changed attested input")
                (case / "attested-page.png").write_bytes(authentic)
                recovered = (case / "page.png").read_bytes()
                data.check((recovered == authentic) == hit, "Wrong end-to-end replay")
                for field in ("base", "affix"):
                    data.check(trace["analysis"][field] == pred[field], "Wrong predicted analysis")
                    h = pred["strips"][field]
                    pixels = outputs.read(h + ".png")
                    data.check(data.digest(pixels) == h and ink.read_answer(pixels) == pred[field], "Wrong original strip")
                    (case / (field + ".png")).write_bytes(pixels)
                summaries.append(dict(
                    split=split, transition=label, id=key, head=r["head"], head_png=r["head_png"],
                    predicted=[pred["base"], pred["affix"]], attested=[r["base"], r["affix"]],
                    predicted_base_sense=trace["base_sense"]["address"], attested_base_sense=r["base_address"],
                    original_page=r["source"], cli_page=data.digest(recovered), exact=hit,
                ))
        query.unlink()
        meta = dict(assessment=RESULT, cli=data.sha(data.ROOT / "scripts/define_from_head.py"), cases=summaries)
        (stage / "replay.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(HERE)


if __name__ == "__main__":
    if HERE.exists():
        raise SystemExit("Examples already released")
    replay()
