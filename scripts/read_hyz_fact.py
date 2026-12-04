"""Read a fixed factual question directly from a pictured oracle-bone sign strip."""
import argparse
import json
from pathlib import Path

import torch
from ilm.hyz_factual_reader import PicturedFacts, QUESTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--view",choices=["facsimile","rubbing"],required=True)
    p.add_argument("--question",choices=list(QUESTIONS),default="topic")
    args = p.parse_args()
    torch.set_num_threads(1)
    answer = PicturedFacts.load().answer(args.source.read_bytes(),args.view,args.question)
    print(json.dumps(answer,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
