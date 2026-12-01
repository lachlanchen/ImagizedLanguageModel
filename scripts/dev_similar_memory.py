"""Development (not a registered test): memory first, test 1. Does a memory of similar contexts add to the
exact-match memory? The space is the small Chinese transformer trained in E11b (its latest finished pass).
Keys: its state at each of the first `--keys` training positions; value: the character that followed.
For a test position the nearest keys vote for what follows, weighted by exp(-distance / T).
Compared and joined, on test positions, with the network's own prediction and with the committed count model.
  dev_similar_memory.py <training positions kept as keys> <test positions> [neighbours]"""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from train_zh_glyph import BATCH, CTX, build, load
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
NK,NT=int(sys.argv[1]),int(sys.argv[2]); KNN=int(sys.argv[3]) if len(sys.argv)>3 else 64
meta,d=load(); model,row=build('T',meta,d)
ck=torch.load(ROOT/'data/zh_glyph/T_long_ckpt.pt',map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); model.eval(); STATE=[None]; model.norm.register_forward_hook(lambda m,i,o: STATE.__setitem__(0,o.detach())); log('network loaded; passes finished',ck.get('pass'))  # the state before the output layer is the key
def states(stream,n_pos,with_probs=False):
    """the network's state before each target of the first n_pos targets (windows of CTX, as it was trained), and the targets"""
    s=torch.from_numpy(stream.astype(np.int64)); nw=n_pos//CTX; H,Y,P=[],[],[]
    with torch.no_grad():
        for a in range(0,nw,BATCH):
            w=torch.stack([s[k*CTX:k*CTX+CTX+1] for k in range(a,min(nw,a+BATCH))]); logits=model(row[w[:,:-1]]); h=STATE[0].reshape(-1,STATE[0].shape[-1]); y=w[:,1:].reshape(-1)
            H.append(h.half()); Y.append(y)
            if with_probs: P.append(model.lex.logq_omega(logits.reshape(-1,logits.shape[-1])).gather(1,y[:,None]).squeeze(1).exp().double())
    return torch.cat(H),torch.cat(Y),(torch.cat(P).numpy() if with_probs else None)
keys,vals,_=states(d['train'],NK); log('memory written: keys',tuple(keys.shape))
dev=np.load(ROOT/'data/zh_glyph/dev.npy'); n_omega=len(meta['omega'])
def neighbours(q):
    """for each query state: distances to its KNN nearest keys and what followed them"""
    D,V=[],[]; K=keys.float(); k2=(K*K).sum(1)
    for a in range(0,len(q),96):
        x=q[a:a+96].float(); dist=x@K.T; dist.mul_(-2).add_(k2).add_((x*x).sum(1,keepdim=True)); dd,ii=dist.topk(KNN,dim=1,largest=False); D.append(dd.clamp_min(0)); V.append(vals[ii]); del dist
    return torch.cat(D),torch.cat(V)
def p_true(D,V,y,T):
    w=torch.softmax(-D/T,1); return (w*(V==y[:,None])).sum(1).double().numpy()
count=Reader.load(ROOT/'models/reader_zh')
def count_probs(stream,n_pos):
    s=stream[:n_pos//CTX*CTX+1].astype(np.int64); f=count._features(s); p,k=count._copy_features(s); return 2.0**(-count._bits(f,p,k).reshape(-1))
out={}
for name,stream,n in (('dev',dev,8192),('test',d['test'],NT)):
    h,y,pn=states(stream,n,True); D,V=neighbours(h); pc=count_probs(stream,n); out[name]=(D,V,y,pn,pc); log(name,'positions',len(y))
D,V,y,pn,pc=out['dev']; scale=float(D[:,0].median())+1e-6
T=min((scale*t for t in (0.25,0.5,1,2,4,8)),key=lambda T: -np.log2(np.maximum(p_true(D,V,y,T),1e-9)).mean()); pk=p_true(D,V,y,T)
def em(cols,rounds=100):
    P=np.stack(cols,1); w=np.full(P.shape[1],1/P.shape[1])
    for _ in range(rounds): post=P*w; post/=post.sum(1,keepdims=True); w=post.mean(0)
    return w
floor=1.0/n_omega; names=['counts','network','similar']; W={c:em([dict(counts=pc,network=pn,similar=np.maximum(pk,0)+floor*1e-3)[x] for x in c]) for c in (('counts','network'),('counts','similar'),('network','similar'),('counts','network','similar'))}
D,V,y,pn,pc=out['test']; pk=p_true(D,V,y,T); cols=dict(counts=pc,network=pn,similar=np.maximum(pk,0)+floor*1e-3)
bits=lambda p: float(-np.log2(p).mean())
res=dict(keys=int(len(keys)),neighbours=KNN,temperature=T,test_positions=int(len(y)),network_passes=ck.get('pass'),found_among_neighbours=float((V==y[:,None]).any(1).double().mean()),
         bits_per_character=dict(counts=bits(pc),network=bits(pn),similar_memory=bits(cols['similar']),**{' + '.join(c): bits(np.stack([cols[x] for x in c],1)@W[c]) for c in W}),shares={' + '.join(c): [round(float(v),3) for v in W[c]] for c in W},seconds=round(time.time()-t0))
print(json.dumps(res,indent=1))
