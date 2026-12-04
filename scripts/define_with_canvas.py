"""Define a pictured word or book headword and expose the order in which its words were filled."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from ilm.indexed_count_canvas import IndexedModel
from ilm.masked_count_definition import MODES
from scripts.sample_count_canvas import frames
from scripts.write_masked_count_definition import FIT


def read_page(raw, kind):
    if kind == "page":
        return {"page.png":raw}, {"page_status":"supplied"}
    if kind == "head":
        from ilm.pictured_head_analysis import JointReader
        from scripts.define_from_head import publish
        return publish(raw,JointReader.load().predict(raw,"joint"))
    if kind == "scan":
        import cv2
        import torch
        from ilm.printed_derivative import Reader
        from scripts.define_from_scan import analyze
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        return analyze(Reader.load(),raw,"greedy")
    raise ValueError("Unknown input type")


def define(raw, kind, mode):
    files, reading = read_page(raw,kind)
    page = files.get("page.png")
    if page is None:
        answer = dict(text="",png=ink.answer(""),length=0,planned_length=None,stop="abstain",trace=[])
    else:
        answer = IndexedModel.load(FIT).predict(page,mode)
    files["answer.png"] = answer.pop("png")
    record = dict(**answer, mode=mode, input_type=kind, source_sha256=sha256(raw).hexdigest(),
                  page_status=reading["page_status"], analysis=reading.get("analysis"),
                  base_sense=reading.get("base_sense"),
                  files={name:sha256(png).hexdigest() for name,png in files.items()})
    return files, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--input",choices=("page","head","scan"),default="page")
    parser.add_argument("--mode",choices=MODES,default="infill")
    parser.add_argument("--steps",action="store_true",help="Export successive word commitments in the final layout")
    parser.add_argument("--out-dir",required=True,type=Path)
    a = parser.parse_args()
    if a.out_dir.exists() and (not a.out_dir.is_dir() or any(a.out_dir.iterdir())):
        parser.error("Choose an empty or new output directory")
    files,record = define(a.image.read_bytes(),a.input,a.mode)
    a.out_dir.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.out_dir.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        for name,raw in files.items():
            (stage/name).write_bytes(raw)
        if a.steps and record["trace"]:
            steps=stage/"steps"
            steps.mkdir()
            for i,raw in enumerate(frames(files["answer.png"],record["trace"])):
                (steps/f"{i:02}.png").write_bytes(raw)
        (stage/"answer.json").write_text(json.dumps(record,indent=2)+"\n")
        stage.rename(a.out_dir)
    print(json.dumps(record))


if __name__=="__main__":
    main()
