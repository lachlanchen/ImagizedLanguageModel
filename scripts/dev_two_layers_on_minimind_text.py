"""Development (not a registered test): our count model on MiniMind's own text with two layers of signs, characters
and MiniMind's tokens, joined unit by unit (a unit is a token, or a run of tokens that share a character) by one
share and by the online unit of E62. Against MiniMind2-Small's 2.335 bits per character on the same held-back text."""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from transformers import AutoTokenizer
from ilm.reader import Reader
import dev_online_mixer as mixer
torch.set_num_threads(2); t0=time.time(); M=ROOT/'data/minimind'; V=6400
tok=AutoTokenizer.from_pretrained(M/'MiniMind2-Small'); text=open(M/'test_own.txt',encoding='utf-8').read()[:131072]
enc=tok(text,add_special_tokens=False,return_offsets_mapping=True); ids=np.asarray(enc['input_ids'],np.int64); off=enc['offset_mapping']
tr=np.load(M/'train_tokens.npy').astype(np.int64); cut=int(len(tr)*0.97)
c0=time.process_time(); tokens=Reader.build(tr[:cut],[str(i) for i in range(V)],tr[cut:],copy=True,log=lambda m:None); token_cpu=time.process_time()-c0
f=tokens._features(ids); p,k=tokens._copy_features(ids); tb=tokens._bits(f,p,k).reshape(-1); nt=len(tb)   # token t (1..nt)
chars=Reader.load(M/'reader_mm'); index={c:i for i,c in enumerate(chars.vocab)}; cid=np.array([index.get(c,0) for c in text],np.int64)
fc=chars._features(cid); pc,kc=chars._copy_features(cid); cb=chars._bits(fc,pc,kc).reshape(-1); nc=len(cb)          # character offset p (1..nc)
# units: runs of tokens over a span of whole characters
units=[]; cur=None
for t in range(1,nt+1):
    s,e=off[t]
    if cur is None or s>=cur[1]: 
        if cur: units.append(cur)
        cur=[s,e,[t]]
    else: cur[1]=max(cur[1],e); cur[2].append(t)
if cur: units.append(cur)
units=[u for u in units if u[0]>=1 and u[1]<=nc+1 and u[1]>u[0]]
pt=np.array([2.0**(-sum(tb[t-1] for t in u[2])) for u in units]); pch=np.array([2.0**(-cb[u[0]-1:u[1]-1].sum()) for u in units]); n_chars=float(sum(u[1]-u[0] for u in units))
cell=np.array([int(f['klen'].reshape(-1)[u[2][0]-1])*10+int(k.reshape(-1)[u[2][0]-1]) for u in units])
b=lambda p: round(float(-np.log2(p).sum()/n_chars),4); half=len(units)//2
a=0.5
for _ in range(100): a=float(np.mean(a*pt[:half]/(a*pt[:half]+(1-a)*pch[:half])))
res=dict(units=len(units),characters=int(n_chars),token_memory_cpu_seconds=round(token_cpu),bits_per_character=dict(characters=b(pch),tokens=b(pt),one_share_whole_text=b(a*pt+(1-a)*pch),online_unit=b(mixer.unit(pch,pt,cell,0.02)),better_of_two_not_a_model=b(np.maximum(pt,pch))),
         share_of_tokens=a,minimind2_small_same_text=2.335,seconds=round(time.time()-t0))
print(json.dumps(res,indent=1))
