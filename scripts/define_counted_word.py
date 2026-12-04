"""Write a free English definition from a word-family page or a headword image."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import definition_count as language
from ilm.pictured_head_analysis import JointReader
from scripts.etym.affix_definition_data import digest
from scripts.full_definition_count import FULL, emit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--head-only",action="store_true",help="Recover the base, affix and base sense from the headword first")
    p.add_argument("--out-dir",required=True,type=Path)
    args=p.parse_args()
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        p.error("Choose an empty or new output directory")
    raw=args.image.read_bytes()
    reader=JointReader.load() if args.head_only else None
    page,answer,timing=emit(language.Model.load(FULL,"ordered"),raw,reader)
    out=answer.pop("png")
    receipt=dict(**answer,**timing,input_sha256=digest(raw),page_sha256=digest(page) if page else None,answer_sha256=digest(out))
    args.out_dir.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        if page:
            (stage/"page.png").write_bytes(page)
        (stage/"answer.png").write_bytes(out)
        (stage/"answer.json").write_text(json.dumps(receipt,indent=2)+"\n")
        stage.rename(args.out_dir)
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
