"""Development (MiniMind's text, a sample; not a registered test): a learner that generalises and is fitted in one pass.
Each token has a meaning image counted from the company it keeps (a truncated SVD of the positive log-ratios of what
stands just before and after it). A context is the superposition of the images of its last K tokens, each in its own
slot; fixed random mixing with a ReLU gives features; the next token is read out linearly, the readout solved in
closed form (ridge regression onto the token that followed). No gradient descent. Compared and joined with the count
system over the same tokens, on held-back text.
  dev_superposed_field.py <training tokens> <K> <image size> <features>"""
import sys, json, time, numpy as np, torch, scipy.sparse as sp
from scipy.sparse.linalg import svds
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from transformers import AutoTokenizer
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time(); c0=time.process_time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
N,K,D0,D=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); LAM=float(sys.argv[5]) if len(sys.argv)>5 else 1.0
M=ROOT/'data/minimind'; tok=AutoTokenizer.from_pretrained(M/'MiniMind2-Small'); V=6400
cache=M/'train_tokens.npy'
if not cache.exists(): np.save(cache,np.asarray(tok(open(M/'train.txt',encoding='utf-8').read(),add_special_tokens=False)['input_ids'],np.int32))
tr=np.load(cache).astype(np.int64)[:N]; test_text=open(M/'test_own.txt',encoding='utf-8').read()[:65536]
te=np.asarray(tok(test_text,add_special_tokens=False)['input_ids'],np.int64); dev=np.load(cache).astype(np.int64)[N:N+60000]
log('tokens: train',len(tr),'test',len(te),'characters per test token',round(len(test_text)/len(te),3))
# meaning images of tokens from their company (counted once)
def images(s):
    nxt=sp.coo_matrix((np.ones(len(s)-1,np.float32),(s[:-1],s[1:])),shape=(V,V)).tocsr(); cnt=np.bincount(s,minlength=V).astype(np.float64)+1
    def ppmi(A):
        A=A.tocoo(); v=np.log(A.data*len(s)/(cnt[A.row]*cnt[A.col])); keep=v>0; return sp.coo_matrix((v[keep],(A.row[keep],A.col[keep])),shape=(V,V))
    X=sp.hstack([ppmi(nxt),ppmi(nxt.T)]).tocsr().astype(np.float32); u,sv,_=svds(X,k=D0); E=u*np.sqrt(sv); return (E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6)).astype(np.float32)
E=torch.from_numpy(images(tr)); log('images',tuple(E.shape))
g=torch.Generator().manual_seed(0); R=torch.randn(D,K*D0,generator=g)/np.sqrt(D0); bias=torch.randn(D,generator=g)*0.1
def feats(s,idx):
    """features of the contexts that end just before positions idx"""
    ctx=torch.stack([torch.from_numpy(s[idx-k]) for k in range(1,K+1)],1)  # (n, K)
    phi=E[ctx].reshape(len(idx),K*D0); return torch.relu(phi@R.T+bias)
A=torch.zeros(D,D,dtype=torch.float64); B=torch.zeros(D,V,dtype=torch.float64); pos=np.arange(K,len(tr))
for a in range(0,len(pos),16384):
    idx=pos[a:a+16384]; Z=feats(tr,idx).double(); A+=Z.T@Z; B.index_add_(1,torch.from_numpy(tr[idx]),Z.T)
log('one pass done')
W=torch.linalg.solve(A+LAM*len(pos)/D*torch.eye(D,dtype=torch.float64),B).float(); fit_cpu=time.process_time()-c0; log('readout solved; CPU seconds',round(fit_cpu))
def probs(s,idx,beta):
    sc=feats(s,idx)@W
    if beta<=0:  # the readout's own estimate of the share of each token, floored at -beta... and renormalised
        q=sc.clamp_min(-beta if beta<0 else 1e-6); return q/q.sum(-1,keepdim=True)
    return torch.softmax(beta*sc,-1)
dpos=np.arange(K,len(dev)); best=None
for beta in (-1e-3,-1e-4,-1e-5,64,256,1024):
    p=torch.cat([probs(dev,dpos[a:a+8192],beta)[torch.arange(len(dpos[a:a+8192])),torch.from_numpy(dev[dpos[a:a+8192]])] for a in range(0,20000,8192)])
    b=float(-torch.log2(p.clamp_min(1e-12)).mean()); best=(b,beta) if best is None or b<best[0] else best
beta=best[1]; log('sharpness chosen on development tokens',beta,'bits per token there',round(best[0],3))
# the count system over the same tokens (counts, cache, induction, copy memory), and the two joined
cut=int(len(tr)*0.95); counts=Reader.build(tr[:cut],[str(i) for i in range(V)],tr[cut:],copy=True,log=lambda m:None)
def count_bits(s):
    f=counts._features(s); p,k=counts._copy_features(s); return counts._bits(f,p,k).reshape(-1)
cb=count_bits(te); n=len(cb); tpos=np.arange(1,n+1); ok=tpos>=K
pf=torch.cat([probs(te,tpos[ok][a:a+8192],beta)[torch.arange(len(tpos[ok][a:a+8192])),torch.from_numpy(te[tpos[ok][a:a+8192]])] for a in range(0,int(ok.sum()),8192)]).numpy().astype(np.float64)
pc=2.0**(-cb[ok]); chars_per_token=len(test_text)/len(te)
dcb=count_bits(dev); dn=len(dcb); dp=np.arange(1,dn+1); dok=dp>=K
dpf=torch.cat([probs(dev,dp[dok][a:a+8192],beta)[torch.arange(len(dp[dok][a:a+8192])),torch.from_numpy(dev[dp[dok][a:a+8192]])] for a in range(0,int(dok.sum()),8192)]).numpy().astype(np.float64); dpc=2.0**(-dcb[dok])
w=0.5
for _ in range(50): w=float(np.mean(w*dpf/(w*dpf+(1-w)*dpc)))
res=dict(training_tokens=int(len(tr)),context_tokens=K,image_size=D0,features=D,ridge=LAM,sharpness=beta,fit_cpu_seconds=round(fit_cpu),test_tokens=int(ok.sum()),
         bits_per_token=dict(counts=float(-np.log2(pc).mean()),field=float(-np.log2(np.maximum(pf,1e-12)).mean()),joined=float(-np.log2(w*np.maximum(pf,1e-12)+(1-w)*pc).mean())),share_of_the_field=w,characters_per_token=chars_per_token)
res['bits_per_character']={k:v/chars_per_token for k,v in res['bits_per_token'].items()}; res['minimind2_small_bits_per_character']=2.335
print(json.dumps(res,indent=1))
