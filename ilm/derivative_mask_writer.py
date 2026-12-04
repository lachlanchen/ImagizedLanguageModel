"""Conditional denoising on word surfaces with a shared generator and source pointer."""
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from ilm import derivative_ink as ink


MAX_SOURCE, MAX_TARGET, WIDTH = 96, 48, 128


def source_words(page):
    decoded = ink.read_source(page)
    terms, fields = [], []
    for i, name in enumerate(ink.FIELDS):
        words = decoded[name].split()
        terms.extend(words)
        fields.extend([i]*len(words))
    if not terms:
        raise ValueError("The source page is empty")
    return terms[:MAX_SOURCE],fields[:MAX_SOURCE]


def pool_surfaces(gen_logits, copy_logits, gate_logits, source_ids, source_pad, total):
    """Sum latent actions yielding the same visible word or EOS."""
    gate=gate_logits.reshape(*gen_logits.shape[:2],1).sigmoid()
    choices=(1-gate)*gen_logits.softmax(-1)
    pointers=copy_logits.masked_fill(source_pad[:,None,:],-torch.inf).softmax(-1)*gate
    out=nn.functional.pad(choices,(0,total-choices.shape[-1]))
    return out.scatter_add(-1,source_ids[:,None,:].expand_as(pointers),pointers)


def attached_mass(gen,copy,gate,src_ids,src_pad,target):
    weight=gate.sigmoid()
    generative=gen.softmax(-1).gather(-1,target.clamp_max(gen.shape[-1]-1).unsqueeze(-1)).squeeze(-1)
    pointers=copy.masked_fill(src_pad[:,None,:],-torch.inf).softmax(-1)
    positions=src_ids[:,None,:]==target[:,:,None]
    return (1-weight)*generative*(target<gen.shape[-1])+weight*(pointers*positions).sum(-1)


class Network(nn.Module):
    def __init__(self, features, output_count, width=WIDTH):
        super().__init__()
        self.register_buffer("features",torch.as_tensor(features,dtype=torch.float32),persistent=False)
        self.word=nn.Embedding(len(features),width,padding_idx=0)
        self.form=nn.Linear(ink.FEATURES,width,bias=False)
        self.field=nn.Embedding(4,width)
        self.position=nn.Embedding(MAX_SOURCE,width)
        self.output_position=nn.Embedding(MAX_TARGET,width)
        self.mask=nn.Parameter(torch.zeros(width))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,3*width,.1,batch_first=True),
                                           2,enable_nested_tensor=False)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,4,3*width,.1,batch_first=True),2)
        self.length=nn.Linear(width,MAX_TARGET)
        self.generate=nn.Linear(width,output_count)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.gate=nn.Linear(width,1)

    def embed(self,ids,visible_features=None):
        form=self.features[ids] if visible_features is None else visible_features
        return self.word(ids)+self.form(form)

    def encode(self,ids,fields,pad,visible_features=None):
        positions=torch.arange(ids.shape[1],device=ids.device)
        x=self.embed(ids,visible_features)+self.field(fields)+self.position(positions)
        state=self.encoder(x,src_key_padding_mask=pad)
        denom=(~pad).sum(1,keepdim=True)
        pooled=state.masked_fill(pad[:,:,None],0).sum(1)/denom
        return state,self.length(pooled)

    def decode_features(self,state,src_pad,draft,masked,draft_pad):
        x=torch.where(masked[:,:,None],self.mask,draft)
        x=x+self.output_position(torch.arange(x.shape[1],device=x.device))
        out=self.decoder(x,state,tgt_key_padding_mask=draft_pad,memory_key_padding_mask=src_pad)
        pointer=self.query(out) @ self.key(state).transpose(1,2) / math.sqrt(out.shape[-1])
        return out,pointer,self.gate(out).squeeze(-1)

    def decode(self,state,src_pad,draft,masked,draft_pad):
        out, pointer, gate = self.decode_features(state, src_pad, draft, masked, draft_pad)
        return self.generate(out), pointer, gate

    def supervised_mass(self, state, src_pad, draft, masked, draft_pad, source_ids, targets):
        """Project exactly the rows of the full decoder state that enter the word loss."""
        out, pointer, gate = self.decode_features(state, src_pad, draft, masked, draft_pad)
        batch, slot = masked.nonzero(as_tuple=True)
        logits = self.generate(out[batch, slot]).unsqueeze(1)
        return attached_mass(
            logits, pointer[batch, slot].unsqueeze(1), gate[batch, slot].unsqueeze(1),
            source_ids[batch], src_pad[batch], targets[batch, slot].unsqueeze(1),
        ).squeeze(1)


def source_addresses(terms,lex,output):
    extended=[]
    known=[]
    for t in terms:
        if t in output:
            known.append(output[t])
        else:
            if t not in extended:
                extended.append(t)
            known.append(len(output)+1+extended.index(t))
    return [lex.get(w,0) for w in terms],known,extended


class Writer:
    def __init__(self,net,vocab,generated):
        self.net=net.eval()
        self.vocab=vocab
        self.generated=generated
        self.lex={v:i+2 for i,v in enumerate(vocab)}
        self.output={v:i+1 for i,v in enumerate(generated)}

    @classmethod
    def load(cls,folder="models/derivative_mask_writer"):
        folder=Path(folder)
        receipt=json.loads((folder/"fit.json").read_bytes())
        for name,expected in receipt["files"].items():
            if sha256((folder/name).read_bytes()).hexdigest()!=expected:
                raise ValueError("Changed model asset "+name)
        tables=json.loads(gzip.decompress((folder/"words.json.gz").read_bytes()))
        features=np.load(folder/"optics.npy",allow_pickle=False)
        generated=tables["lexical"][:tables["output_count"]]
        net=Network(features,len(generated)+1)
        net.load_state_dict(load_file(str(folder/"writer.safetensors")))
        return cls(net,tables["lexical"],generated)

    @torch.inference_mode()
    def predict(self,page,passes=4):
        if passes not in (1,4):
            raise ValueError("Use one or four passes")
        terms,fields=source_words(page)
        ids,addresses,extra=source_addresses(terms,self.lex,self.output)
        src=torch.tensor([ids])
        form=self.net.features[src].clone()
        for i,(ix,term) in enumerate(zip(ids,terms)):
            if ix==0:
                form[0,i]=torch.from_numpy(ink.spelling(term))
        pad=torch.zeros_like(src,dtype=torch.bool)
        state,length=self.net.encode(src,torch.tensor([fields]),pad,form)
        count=int(length.argmax())+1
        masked=torch.ones((1,count),dtype=torch.bool)
        blank=torch.zeros_like(masked)
        surfaces=[None,*self.generated,*extra]
        src_idx=torch.tensor([addresses])
        output=np.zeros(count,dtype=np.int64)
        draft=torch.zeros((1,count,self.net.mask.numel()))
        trace=[]
        for step in range(1,passes+1):
            gen,ptr,gate=self.net.decode(state,pad,draft,masked,blank)
            probabilities=pool_surfaces(gen,ptr,gate,src_idx,pad,len(surfaces))[0]
            best_p,top=probabilities.max(-1)
            ranked=sorted((i for i in range(count) if masked[0,i]),key=lambda i:(-float(best_p[i]),i))
            want=math.ceil(count*step/passes)-(count-len(ranked))
            chosen=ranked[:want]
            for i in chosen:
                address=int(top[i])
                output[i]=address
                term=surfaces[address]
                lex_id=1 if term is None else self.lex.get(term,0)
                vector=None if lex_id else torch.from_numpy(ink.spelling(term))
                draft[0,i]=self.net.embed(torch.tensor(lex_id),vector)
                masked[0,i]=False
            trace.append(dict(committed=chosen,addresses=[int(top[i]) for i in chosen],
                              p=[float(best_p[i]) for i in chosen]))
        stop_at=next((i for i,x in enumerate(output) if x==0),count)
        words=[surfaces[x] for x in output[:stop_at]]
        text=" ".join(words)
        return dict(png=ink.answer(text),text=text,length=len(words),stop="eos" if stop_at<count else "no_eos",
                    trace=dict(count=count,stages=trace,inserted_source_surfaces=extra))


def render_args(parser):
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--trace",type=Path,required=True)
    parser.add_argument("--passes",type=int,choices=(1,4),default=4)
