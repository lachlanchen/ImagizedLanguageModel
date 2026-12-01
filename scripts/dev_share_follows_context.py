"""Development (validation text only; not a registered test): the share of the letter route following the
context. In E57 the share a is one number. Here it depends on how much of the word history the word memory
has seen (0 to 3 words) and is fitted by EM on the first half of the validation text."""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import e14_counts_cache_induction as e14, e47_english as e47, e57_layers_of_signs as e57
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time()
train,dev=e47.text_of('train'),e47.text_of('validation'); half=len(dev)//2
vocab={}
for w in train.split(' '): vocab.setdefault(w,len(vocab))
NEW=len(vocab); words=list(vocab)+['<new>']; enc=lambda T: np.array([vocab.get(w,NEW) for w in T.split(' ')],np.int64)
plain=Reader.build(enc(train),words,enc(dev[:half]),copy=True,log=lambda m:None); letter=Reader.load(ROOT/'models/reader_en')
def parts(text):
    lb,_=e57.letter_bits(letter,text); d=enc(text); feat=plain._features(d); prob,kind=plain._copy_features(d)
    wb=plain._bits(feat,prob,kind).reshape(-1); klen=feat['klen'].reshape(-1)
    k,start,L,known=e57.lay_out(text,d,NEW,len(lb),len(wb)); cs=np.concatenate([[0],np.cumsum(lb)])
    return np.where(known,2.0**(-wb[k-1]),0.0),2.0**(-(cs[start+L]-cs[start-1])),klen[k-1],(L+1).astype(float)
pw,pl,kl,ch=parts(dev[:half]); a=np.full(4,0.1)
for _ in range(50):
    post=a[kl]*pl/((1-a[kl])*pw+a[kl]*pl); a=np.array([post[kl==c].mean() if (kl==c).any() else 0.1 for c in range(4)])
one=min((0.05,0.1,0.2),key=lambda x: (-np.log2((1-x)*pw+x*pl)).sum())
pw2,pl2,kl2,ch2=parts(dev[half:])
res=dict(shares_by_history_seen={str(c):float(a[c]) for c in range(4)},share_of_words_by_history={str(c):float((kl2==c).mean()) for c in range(4)},one_share=one,
         joined_one_share=float((-np.log2((1-one)*pw2+one*pl2)).sum()/ch2.sum()),joined_share_follows_history=float((-np.log2((1-a[kl2])*pw2+a[kl2]*pl2)).sum()/ch2.sum()),seconds=round(time.time()-t0))
print(json.dumps(res,indent=1))
