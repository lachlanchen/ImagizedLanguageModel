"""Development (not a registered test): a trained network plus a memory written in one pass.
The network is MiniMind's released 26M model, unchanged. The new material is Chinese Wikipedia, which is not its
training text. The memory is our count system (counts, cache, induction, copy memory) built once over the Wikipedia
training text in MiniMind's own tokens. On held-back Wikipedia text: the network alone, the memory alone, and the two
joined token by token with one share fitted on development text. No gradient step is taken anywhere.
  dev_network_plus_memory.py <training characters> <test characters>"""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from transformers import AutoModelForCausalLM, AutoTokenizer
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time(); c0=time.process_time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
NTR,NTE=int(sys.argv[1]),int(sys.argv[2]); M=ROOT/'data/minimind'; Z=ROOT/'data/zh_glyph'; WINDOW=512
omega=json.loads((Z/'omega.json').read_text())['omega']; text_of=lambda name,n: ''.join(omega[i] for i in np.load(Z/f'{name}.npy')[:n])
tok=AutoTokenizer.from_pretrained(M/'MiniMind2-Small'); V=6400
def tokens(name,n):
    f=M/f'wiki_{name}_{n}_tokens.npy'
    if not f.exists(): np.save(f,np.asarray(tok(text_of(name,n),add_special_tokens=False)['input_ids'],np.int32))
    return np.load(f).astype(np.int64)
tr,dv,te=tokens('train',NTR),tokens('dev',NTE),tokens('test',NTE); log('tokens: train',len(tr),'dev',len(dv),'test',len(te),'characters per test token',round(NTE/len(te),3))
cut=int(len(tr)*0.97); c1=time.process_time(); memory=Reader.build(tr[:cut],[str(i) for i in range(V)],tr[cut:],copy=True,log=lambda m:None); memory_cpu=time.process_time()-c1; log('memory written; CPU seconds',round(memory_cpu))
model=AutoModelForCausalLM.from_pretrained(M/'MiniMind2-Small',torch_dtype=torch.float32).eval(); bos=tok.bos_token_id
def network(ids):
    """the network's probability of every token, in windows of 512 that start afresh after its begin token"""
    out=np.zeros(len(ids)); sure=np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0,len(ids),WINDOW):
            piece=ids[s:s+WINDOW]; x=torch.tensor([[bos]+piece.tolist()]); lp=torch.log_softmax(model(x).logits[0,:len(piece)].double(),-1)
            out[s:s+len(piece)]=lp[torch.arange(len(piece)),torch.from_numpy(piece)].exp().numpy(); sure[s:s+len(piece)]=lp.max(1).values.exp().numpy()
    SURE.append(sure); return out
SURE,MATCH=[],[]
def remembered(ids):
    f=memory._features(ids); p,k=memory._copy_features(ids); MATCH.append((f['klen'].reshape(-1),k.reshape(-1))); return 2.0**(-memory._bits(f,p,k).reshape(-1))   # tokens 1 .. n
res={}
pn_d=network(dv); pm_d=remembered(dv); n=len(pm_d); a=0.5
for _ in range(100): a=float(np.mean(a*pm_d/(a*pm_d+(1-a)*pn_d[1:n+1])))
log('share of the memory, fitted on development text',round(a,3))
c2=time.process_time(); pn=network(te); net_cpu=time.process_time()-c2; pm=remembered(te); n=len(pm); pn=pn[1:n+1]; chars=NTE*n/len(te)
bits=lambda p: float(-np.log2(p).sum())
res=dict(network='MiniMind2-Small (26M parameters), released weights, unchanged',training_characters_of_new_text=NTR,memory_tokens=int(cut),memory_cpu_seconds=round(memory_cpu),share_of_memory=a,test_tokens=int(n),
         bits_per_token=dict(network=bits(pn)/n,memory=bits(pm)/n,joined=bits(a*pm+(1-a)*pn)/n),
         bits_per_character=dict(network=bits(pn)/chars,memory=bits(pm)/chars,joined=bits(a*pm+(1-a)*pn)/chars),
         tokens_where_memory_is_better=float((pm>pn).mean()),network_scoring_cpu_seconds=round(net_cpu),seconds=round(time.time()-t0))
# a share that depends on the context: how many tokens of history the memory has met, how long a stretch it can copy, how sure the network is
def cells(i,n):
    klen,kind=MATCH[i]; sure=SURE[i][1:n+1]; return klen[:n]*100+kind[:n]*10+np.digitize(sure,[0.1,0.3,0.6,0.9])
cd=cells(0,len(pm_d)); share={}
for c in np.unique(cd):
    m=cd==c; x=a
    for _ in range(100): x=float(np.mean(x*pm_d[m]/(x*pm_d[m]+(1-x)*pn_d[1:len(pm_d)+1][m])))
    share[int(c)]=x if m.sum()>=50 else a
ct=cells(1,n); at=np.array([share.get(int(c),a) for c in ct])
res['bits_per_character']['joined, share by context']=bits(at*pm+(1-at)*pn)/chars; res['bits_per_token']['joined, share by context']=bits(at*pm+(1-at)*pn)/n; res['context_cells']=len(share)
res['better of the two at each token (not a model)']=bits(np.maximum(pm,pn))/chars
print(json.dumps(res,indent=1,ensure_ascii=False))
np.savez_compressed(M/'network_plus_memory_dev.npz',pn=pn,pm=pm)
