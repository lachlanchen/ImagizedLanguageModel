"""Return the selected target image from lexical evidence or an unlabelled visual candidate set."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm.dictionary_stream import DictionaryStream, read_strip, strip
from ilm.visual_lm.word_graph import GraphReader,field
from scripts.etym.word_graph import MODEL, PROMPTS, WORK
from scripts.write_dictionary_stream import rendered


class GraphWriter:
    def __init__(self,arm='linked'):
        self.language=DictionaryStream(512).eval()
        self.language.load_state_dict(load_file(str(MODEL/'language.safetensors')))
        self.graph=GraphReader().eval()
        self.graph.load_state_dict(load_file(str(MODEL/(arm+'.safetensors'))))

    def encode(self,ink):
        x=self.language.optical(torch.from_numpy(ink.copy()))[None]
        return field(self.language,x,torch.tensor([len(ink)]))

    @torch.inference_mode()
    def select(self,subject,question,values,keys=None):
        if not values or any(len(v)==0 for v in values):
            raise ValueError('At least one nonempty target image is required')
        q=self.encode(question)
        if keys is None:
            candidates=self.graph.targets(torch.cat([self.encode(x) for x in values]))
            scores=self.graph.query(self.encode(subject),q)@candidates.T
        else:
            if len(keys)!=len(values):raise ValueError('Image key count differs from target count')
            candidates=self.graph.relation(torch.cat([self.encode(x) for x in keys]))
            scores=self.graph.relation(q)@candidates.T
        i=int(scores[0].argmax())
        return i,values[i].copy()


def local_card(head,source):
    rows=json.loads((WORK/'corpus.json').read_text())['triples']
    pairs=sorted({(r['rel'],r['target']) for r in rows if r['head'].casefold()==head.casefold() and (not source or r['src']==source)})
    if not pairs:raise ValueError('No eligible local record for this headword')
    bank={}
    if any(t.startswith('@ink/') for _,t in pairs):
        with np.load(WORK/'historic.npz') as z:bank=dict(zip(z['keys'],z['ink']))
    def picture(t):
        return bank[t][None] if t.startswith('@ink/') else rendered(t)
    return rendered(head),[rendered(PROMPTS[r][0]) for r,_ in pairs],[picture(t) for _,t in pairs],pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--card',type=Path,help='JSON naming subject.png and rows of key and target PNG paths')
    src.add_argument('--word',help='Use the local, privately prepared evidence for this headword')
    p.add_argument('--source',choices=['graph','hanziyuan','wiktionary'])
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument('--question');q.add_argument('--question-png',type=Path)
    p.add_argument('--unlabelled',action='store_true',help='Rank only the supplied target pictures')
    p.add_argument('--arm',choices=['plain','linked'],default='linked')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    if args.card:
        card=json.loads(args.card.read_text())
        def load(name):return read_strip(args.card.parent/name)
        subject=load(card['subject']);values=[load(r['target']) for r in card['rows']]
        keys=None if args.unlabelled else [load(r['key']) for r in card['rows']]
    else:
        subject,keys,values,_=local_card(args.word,args.source)
    question=rendered(args.question) if args.question else read_strip(args.question_png)
    i,output=GraphWriter(args.arm).select(subject,question,values,None if args.unlabelled else keys)
    strip(output).save(args.output);print('Selected row',i+1)


if __name__=='__main__':main()
