"""Development (labels of the development sentences only; not a registered test): structure found from Egyptian
hieroglyphic sentences given as bare rows of signs. Scored against the Egyptologists' words, parts of speech and lemmas."""
import sys, json, gzip, collections, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from ilm import discover
S=[json.loads(l) for l in gzip.open(ROOT/'datasets/ilm_etym/egy/sentences.jsonl.gz','rt')]
gold=[[discover.signs_of(w) for w in s['hieroglyphs'].split()] for s in S]; rows=[[c for w in g for c in w] for g in gold]
DEV=[i for i in range(len(S)) if i%5==3]
W=discover.Words(rows)
def f1(idx):
    tp=fp=fn=0
    for i in idx:
        truth=[]; 
        for w in gold[i][:-1]: truth+= [False]*(len(w)-1)+[True]
        truth+= [False]*(len(gold[i][-1])-1) if gold[i] else []
        got=W.boundaries(rows[i])
        for t,g in zip(truth,got): tp+=t and g; fp+=(not t) and g; fn+=t and (not g)
    p,r=tp/max(tp+fp,1),tp/max(tp+fn,1); return round(p,3),round(r,3),round(2*p*r/max(p+r,1e-9),3)
out={}
W.settle(rows); out['otsu']=dict(cut=round(W.cut,2),prf=f1(DEV),signs_per_word=round(sum(map(len,rows))/sum(len(W.cut_row(r)) for r in rows),2))
for L in (2.5,3.0,3.5):
    W.settle(rows,per_word=L); out[f'per_word={L}']=dict(cut=round(W.cut,2),prf=f1(DEV))
# every place a boundary / none: the trivial readings
truth_rate=sum(len(g)-1 for i in DEV for g in [gold[i]])/max(sum(len(rows[i])-1 for i in DEV),1); out['share of places that are boundaries']=round(truth_rate,3)
print(json.dumps(out,indent=1))
# classes of words, from the scholars' words (what company alone can tell)
for name,sents in (('gold words',gold),):
    words,T=discover.company(sents,anchors=200,reach=1,min_count=5); lab=discover.classes(T,12); cl=dict(zip(words,lab))
    tag=collections.defaultdict(collections.Counter)
    for i in DEV:
        for w,t in zip(gold[i],S[i]['upos']):
            if w in cl: tag[cl[w]][t]+=1
    tot=sum(sum(c.values()) for c in tag.values()); hit=sum(c.most_common(1)[0][1] for c in tag.values()); base=collections.Counter(t for i in DEV for w,t in zip(gold[i],S[i]['upos']) if w in cl).most_common(1)[0][1]
    print(name,'word types grouped',len(words),'tokens',tot,'class purity %.3f'%(hit/tot),'most frequent tag alone %.3f'%(base/tot)); print({int(c):dict(v.most_common(3)) for c,v in tag.items()})
# one word, several spellings
words,T=discover.company(gold,anchors=300,reach=2,min_count=5); X=T/np.linalg.norm(T,axis=1,keepdims=True); widx={w:i for i,w in enumerate(words)}
lem=collections.defaultdict(set)
for i in DEV:
    for w,l in zip(gold[i],S[i]['lemmas']):
        if w in widx: lem[l.split('|')[0]].add(w)
pairs=[(a,b) for v in lem.values() if len(v)>1 for a in v for b in v if a!=b]
def mrr(score):
    rr=[]
    for a,b in pairs:
        s=score(a); s[widx[a]]=-np.inf; rr.append(1.0/(1+int((s>s[widx[b]]).sum())))
    return round(float(np.mean(rr)),4),round(float(np.mean(np.array(rr)==1.0)),4)
shape=lambda a: np.array([discover.alike(a,w) for w in words])
comp=lambda a: X@X[widx[a]]
print('spellings of one word: queries',len(pairs),'among',len(words),'words; chance MRR about',round(float(np.mean([1/k for k in range(1,len(words))])),4))
print(' by company',mrr(comp),' by shared signs',mrr(shape),' both',mrr(lambda a: comp(a)+shape(a)))
