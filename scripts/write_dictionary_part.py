"""Read a pictured dictionary headword and write the selected part as a PNG."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from ilm.visual_lm.dictionary_parts import PartField
from scripts.etym.dictionary_parts import H,W,MODEL,canvas


class Reader:
    def __init__(self,arm='book_warm',device='cpu',folder=MODEL):
        self.labels=json.loads((folder/'labels.json').read_text())
        self.images=np.load(folder/'answers.npy',allow_pickle=False)
        if self.images.shape!=(len(self.labels),H,W): raise ValueError('Inconsistent answer inventory')
        self.net=PartField(len(self.labels)).to(device).eval()
        self.net.load_state_dict(load_file(str(folder/(arm+'.safetensors'))))
        self.device=device

    @torch.inference_mode()
    def read(self,ink,domain):
        ids=np.array([i for i,(d,_) in enumerate(self.labels) if d==domain])
        if not len(ids): raise ValueError('Unknown dictionary task')
        scores=self.net(torch.from_numpy(ink.copy()).to(self.device)[:,None].float()/255)
        return ids[scores[:,ids].argmax(1).cpu().numpy()]

    def write(self,ink,domain):
        return self.images[self.read(ink,domain)]


def pictured(path):
    with Image.open(path) as im:
        im=im.convert('L')
        if im.height!=H or im.width>W:
            raise ValueError('Expected a 32-pixel-high print strip at most 144 pixels wide')
        ink=255-np.asarray(im)
    out=np.zeros((H,W),np.uint8)
    out[:,-ink.shape[1]:]=ink
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--image',type=Path);source.add_argument('--text')
    p.add_argument('--task',choices=['en','zh'],required=True)
    p.add_argument('--arm',choices=['book_warm','supervised'],default='book_warm')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    x=pictured(a.image) if a.image else canvas(a.text)
    reader=Reader(a.arm)
    idx=reader.read(x[None],a.task)[0]
    Image.fromarray(255-reader.images[idx]).save(a.output)
    print(reader.labels[idx][1])


if __name__=='__main__': main()
