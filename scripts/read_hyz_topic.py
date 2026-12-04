"""Read the main subject of a presegmented oracle inscription from visual sign counts."""
import argparse
import json
from pathlib import Path

import torch
from ilm.hyz_optical_topic import OpticalTopic
from ilm.oracle_account_reader import VIEWS


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--view",choices=VIEWS,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(OpticalTopic.load().answer(a.source.read_bytes(),a.view),ensure_ascii=False,indent=2))
