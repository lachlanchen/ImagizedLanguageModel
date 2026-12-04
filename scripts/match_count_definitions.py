"""Match two pictured definitions to two pictured word-family pages by joint likelihood."""

import argparse
import json
from pathlib import Path

from ilm import definition_count as language
from scripts.train_definition_count import FIT


def match(model, sources, definitions):
    if len(sources)!=2 or len(definitions)!=2:
        raise ValueError("Supply two source PNGs and two definition PNGs")
    pages = [language.Page.read(raw) for raw in sources]
    candidates = [language.target_words(raw) for raw in definitions]
    losses = [[model.score(page, words) for words in candidates] for page in pages]
    advantage = losses[0][1]+losses[1][0]-losses[0][0]-losses[1][1]
    if abs(advantage)<=1e-9:
        order = None
    else:
        order = [1,2] if advantage>0 else [2,1]
    return dict(definition_number_for_each_source=order, input_order_advantage_bits=advantage,
                bits_by_source_and_definition=losses, tie_tolerance_bits=1e-9)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs=2,required=True,type=Path)
    p.add_argument("--definitions",nargs=2,required=True,type=Path)
    p.add_argument("--mode",choices=language.MODES,default="ordered")
    args=p.parse_args()
    result=match(language.Model.load(FIT,args.mode),[p.read_bytes() for p in args.sources],
                 [p.read_bytes() for p in args.definitions])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
