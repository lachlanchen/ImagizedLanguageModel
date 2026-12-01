"""Development (validation text only; not a registered test): a route through classes of words.
Counting knows a context only if it has met those very words. Here words are grouped by the company they keep
(found from the text; no labels), the count system of E14 is built over the stream of classes, and a word's
probability by this route is P(its class | classes before) * P(the word | its class). Joined with the word
route and the letter route of E57 by shares fitted by EM on the first half of the validation text."""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import e47_english as e47, e57_layers_of_signs as e57
from ilm import discover
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
K=int(sys.argv[1]) if len(sys.argv)>1 else 256; MINC=5
train,dev=e47.text_of('train'),e47.text_of('validation'); half=len(dev)//2
vocab={}
for w in train.split(' '): vocab.setdefault(w,len(vocab))
NEW=len(vocab); words=list(vocab)+['<new>']; enc=lambda T: np.array([vocab.get(w,NEW) for w in T.split(' ')],np.int64)
tr=enc(train)
# classes from company, on the training text as one row of word numbers
names,T=discover.company([tr.tolist()],anchors=200,reach=1,min_count=MINC); lab=discover.classes(T,K)
cls=np.full(NEW+1,K,np.int64); cls[np.asarray(names)]=lab   # words met fewer than MINC times, and new words, are one class
log('classes',K,'words grouped',len(names))
cnt=np.bincount(tr,minlength=NEW+1).astype(np.float64); ccnt=np.bincount(cls[tr],minlength=K+1).astype(np.float64)
in_class=np.where(cnt>0,cnt/np.maximum(ccnt[cls],1),0.0)  # P(word | its class); zero for a word never met
plain=Reader.build(tr,words,enc(dev[:half]),copy=True,log=lambda m:None)
classy=Reader.build(cls[tr],[str(i) for i in range(K+1)],cls[enc(dev[:half])],copy=True,log=lambda m:None)
log('systems built; class bits on fit half',round(classy.info.get('development_bits_with_copy',0),3))
letter=Reader.load(ROOT/'models/reader_en')
def bits(system,ids):
    f=system._features(ids); p,k=system._copy_features(ids); return system._bits(f,p,k).reshape(-1)
def parts(text):
    lb,_=e57.letter_bits(letter,text); d=enc(text); wb=bits(plain,d); cb=bits(classy,cls[d])
    k,start,L,known=e57.lay_out(text,d,NEW,len(lb),min(len(wb),len(cb))); cs=np.concatenate([[0],np.cumsum(lb)])
    return np.where(known,2.0**(-wb[k-1]),0.0),2.0**(-cb[k-1])*in_class[d[k]],2.0**(-(cs[start+L]-cs[start-1])),(L+1).astype(float),known
pw,pc,pl,ch,kn=parts(dev[:half]); w=np.array([0.6,0.3,0.1])
for _ in range(100):
    P=np.stack([pw,pc,pl],1)*w; post=P/P.sum(1,keepdims=True); w=post.mean(0)
pw2,pc2,pl2,ch2,kn2=parts(dev[half:])
two=min((0.05,0.1,0.2),key=lambda a:(-np.log2((1-a)*pw+a*pl)).sum())
res=dict(classes=K,shares=dict(words=float(w[0]),classes=float(w[1]),letters=float(w[2])),class_route_bits_per_known_word=float(-np.log2(np.maximum(pc2[kn2],1e-300)).mean()),word_route_bits_per_known_word=float(-np.log2(pw2[kn2]).mean()),
         share_of_known_words_where_class_route_is_better=float((pc2[kn2]>pw2[kn2]).mean()),
         joined_two_routes=float((-np.log2((1-two)*pw2+two*pl2)).sum()/ch2.sum()),joined_three_routes=float((-np.log2(np.stack([pw2,pc2,pl2],1)@w)).sum()/ch2.sum()),seconds=round(time.time()-t0))
print(json.dumps(res,indent=1))
