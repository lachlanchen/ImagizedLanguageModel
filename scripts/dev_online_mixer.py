"""Development (text already used by E60; not a registered test): one online unit that learns when to trust the memory
against the network. Per token it has the context cell of E60 and two running averages of how much better the memory
has just been than the network (fast and slow). Its share is a logistic function of a weight for the cell, the two
averages and a bias; after each token every weight moves a small step down the gradient of the join's loss on that
token. One pass, no fitting beforehand.
  dev_online_mixer.py cache <name> <split> <from> <to>     score a span of text by network and memory, per token
  dev_online_mixer.py mix <name> [<name> ...]               run the mixer and the earlier rules on cached spans"""
import sys, json, time, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
OUT=ROOT/'data/e60'
def cache(name,split,a,b):
    import torch, e60_network_plus_memory as e
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilm.reader import Reader
    torch.set_num_threads(2); M,Z=e.M,e.Z
    omega=json.loads((Z/'omega.json').read_text())['omega']; text=''.join(omega[i] for i in np.load(Z/f'{split}.npy')[a:b])
    tok=AutoTokenizer.from_pretrained(M/'MiniMind2-Small'); x=np.asarray(tok(text,add_special_tokens=False)['input_ids'],np.int64)
    tr=np.load(M/f'wiki_train_{e.N_TRAIN}_tokens.npy').astype(np.int64); cut=int(len(tr)*0.97)
    memory=Reader.build(tr[:cut],[str(i) for i in range(e.V)],tr[cut:],copy=True,log=lambda m:None)
    model=AutoModelForCausalLM.from_pretrained(M/'MiniMind2-Small',torch_dtype=torch.float32).eval(); bos=tok.bos_token_id
    pn,sure=np.zeros(len(x)),np.zeros(len(x))
    with torch.no_grad():
        for s in range(0,len(x),e.WINDOW):
            piece=x[s:s+e.WINDOW]; lp=torch.log_softmax(model(torch.tensor([[bos]+piece.tolist()])).logits[0,:len(piece)].double(),-1)
            pn[s:s+len(piece)]=lp[torch.arange(len(piece)),torch.from_numpy(piece)].exp().numpy(); sure[s:s+len(piece)]=lp.max(1).values.exp().numpy()
    f=memory._features(x); p,k=memory._copy_features(x); pm=2.0**(-memory._bits(f,p,k).reshape(-1)); n=len(pm)
    cell=f['klen'].reshape(-1)[:n]*100+k.reshape(-1)[:n]*10+np.digitize(sure[1:n+1],[0.1,0.3,0.6,0.9])
    np.savez_compressed(OUT/f'tokens_{name}.npz',pn=pn[1:n+1],pm=pm,cell=cell,chars=len(text)*n/len(x)); print(name,'tokens',n)
def unit(pn,pm,cell,eta=0.05,fast=0.3,slow=0.03,averages=True,cells=True):
    w_cell={}; w=np.zeros(3); zf=zs=0.0; out=np.empty(len(pn))
    for t in range(len(pn)):
        c=int(cell[t]); u=(w_cell.get(c,0.0) if cells else 0.0)+w[0]+(w[1]*zf+w[2]*zs if averages else 0.0); a=1/(1+np.exp(-u)); mix=a*pm[t]+(1-a)*pn[t]; out[t]=mix
        g=a*(1-a)*(pm[t]-pn[t])/mix   # the slope of the log of the join in the unit's sum
        if cells: w_cell[c]=w_cell.get(c,0.0)+eta*g
        w[0]+=eta*g
        if averages: w[1]+=eta*g*zf; w[2]+=eta*g*zs
        d=np.log(max(pm[t],1e-12))-np.log(max(pn[t],1e-12)); zf+=fast*(d-zf); zs+=slow*(d-zs)
    return out
def following(pn,pm,alpha=0.1,eta=0.25):
    w,p=0.5,np.empty(len(pn))
    for t in range(len(pn)):
        p[t]=w*pm[t]+(1-w)*pn[t]; a,b=w*pm[t]**eta,(1-w)*pn[t]**eta; w=a/(a+b); w=(1-alpha)*w+alpha*(1-w)
    return p
if __name__!='__main__': pass
elif sys.argv[1]=='cache': cache(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
else:
    for name in sys.argv[2:]:
        z=np.load(OUT/f'tokens_{name}.npz'); pn,pm,cell,chars=z['pn'],z['pm'],z['cell'],float(z['chars']); b=lambda p: round(float(-np.log2(p).sum()/chars),4)
        res=dict(network=b(pn),memory=b(pm),one_share_0p4=b(0.4*pm+0.6*pn),following=b(following(pn,pm)),better_of_two=b(np.maximum(pn,pm)))
        for eta in (0.02,0.05,0.1):
            res[f'unit eta={eta}']=b(unit(pn,pm,cell,eta)); res[f'unit eta={eta}, cells only']=b(unit(pn,pm,cell,eta,averages=False)); res[f'unit eta={eta}, averages only']=b(unit(pn,pm,cell,eta,cells=False))
        print(name,json.dumps(res,indent=1))
