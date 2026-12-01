"""Development (validation text only; not a registered test): meaning images for every word.
E57 gave an image to the 4,096 most frequent words only. Here every word has one, kept sparse: the entry of
word u's image at candidate w is log(1 + N(u, w) / (kappa p(w))), where N counts how often w stood 4 to 64 words
after u (pairs seen once are not kept). The image of a page is the sum of its words' images; the word route's
prediction is tilted by the fit. Compared, on the second half of the validation text, with no image and with
the 4,096-word image, each joined with the registered letter system as in E57."""
import sys, json, time, numpy as np, torch, scipy.sparse as sp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import e14_counts_cache_induction as e14, e47_english as e47, e57_layers_of_signs as e57
from ilm.reader import Reader
from ilm.visual_lm.ptlm_memory import BOS
from ilm.visual_lm.zh_hybrid import dense_kn
torch.set_num_threads(2); t0=time.time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
NEAR,FAR,KAPPA,MIN_PAIR,LAMS,SHARE=4,64,300.0,int(sys.argv[1]) if len(sys.argv)>1 else 2,(0.5,1.0,2.0),0.1
train,dev=e47.text_of('train'),e47.text_of('validation')
half=len(dev)//2; fit_text,eval_text=dev[:half],dev[half:]
vocab={}
for w in train.split(' '): vocab.setdefault(w,len(vocab))
NEW=len(vocab); V=NEW+1; words=list(vocab)+['<new>']; enc=lambda T: np.array([vocab.get(w,NEW) for w in T.split(' ')],np.int64)
tr=enc(train)
# the images, counted once
N=sp.csr_matrix((V,V),dtype=np.float32)
for d0 in range(NEAR,FAR+1,8):
    rows=np.concatenate([tr[:-d] for d in range(d0,min(d0+8,FAR+1))]); cols=np.concatenate([tr[d:] for d in range(d0,min(d0+8,FAR+1))])
    N=N+sp.coo_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(V,V)).tocsr()
p=np.bincount(tr,minlength=V).astype(np.float64); p/=p.sum()
N.data[N.data<MIN_PAIR]=0; N.eliminate_zeros()
S=N.tocoo(); S=sp.csr_matrix((np.log1p(S.data/(KAPPA*np.maximum(p[S.col],1e-300))).astype(np.float32),(S.row,S.col)),shape=(V,V))
log('images counted: pairs kept',S.nnz,'MB',round((S.data.nbytes+S.indices.nbytes+S.indptr.nbytes)/2**20))
def tilted(mem,W,lams,chunk=128):
    n,span=W.shape[0],W.shape[1]-1; out={lam:np.zeros((n,span)) for lam in lams}
    for a in range(0,n,chunk):
        Wc=W[a:a+chunk]; m=len(Wc); Sx=Wc+2; rows=np.arange(m); H=np.zeros((m,V),np.float32); cnt=np.zeros(m)
        for j in range(1,span+1):
            if j>=NEAR:
                h=Wc[:,j-NEAR]
                for r in range(m):
                    lo,hi=S.indptr[h[r]],S.indptr[h[r]+1]; H[r,S.indices[lo:hi]]+=S.data[lo:hi]
                cnt+=1
            ctx=np.stack([Sx[:,j-k] if j-k>=0 else np.full(m,BOS) for k in (3,2,1)],1)
            P=dense_kn(mem,ctx,V); y=Wc[:,j]; py=P[rows,y].astype(np.float64); s=H/np.maximum(cnt,1)[:,None]
            for lam in lams:
                out[lam][a:a+m,j-1]=py*np.exp(lam*s[rows,y].astype(np.float64))/(1.0+(P*np.expm1(lam*s)).sum(1,dtype=np.float64))
    return out
plain=Reader.build(tr,words,enc(fit_text),copy=True,log=lambda m:None); log('word system built')
fit_ids=enc(fit_text); feat=e14.features(plain.mem,fit_ids); tl=tilted(plain.mem,e14.windows(fit_ids),LAMS); log('fit half tilted')
fits={lam:e14.fit(dict(feat,kn=tl[lam]),V) for lam in LAMS}; lam=min(fits,key=lambda k:fits[k]['dev_bits'])
log('strength chosen',lam,{k:round(v['dev_bits'],4) for k,v in fits.items()},'without image',round(plain.par['dev_bits'],4))
# evaluation half, joined with letters as in E57
letter=Reader.load(ROOT/'models/reader_en'); lb,_=e57.letter_bits(letter,eval_text)
d=enc(eval_text); k,start,L,known=e57.lay_out(eval_text,d,NEW,len(lb),((len(d)-1)//64)*64)
cs=np.concatenate([[0],np.cumsum(lb)]); letters=cs[start+L]-cs[start-1]; chars=float((L+1).sum())
f2=e14.features(plain.mem,d); none=e14.apply(f2,plain.par,V).reshape(-1)[k-1]
t2=tilted(plain.mem,e14.windows(d),(lam,))[lam]; allw=e14.apply(dict(f2,kn=t2),fits[lam],V).reshape(-1)[k-1]
res=dict(min_pair=MIN_PAIR,pairs=int(S.nnz),strength=lam,characters=int(chars),word_bits_known=dict(none=float(none[known].mean()),all_words=float(allw[known].mean())),
         joined=dict(none=float(e57.joined(none,known,letters,SHARE).sum()/chars),all_words=float(e57.joined(allw,known,letters,SHARE).sum()/chars)),seconds=round(time.time()-t0))
print(json.dumps(res,indent=1))
