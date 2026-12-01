"""Development (validation data and faces already used; not a registered test): reading for meaning in one pass.
  dev_gist.py <emotion training passages> <news training passages>"""
import sys, json, time, numpy as np, pandas as pd, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import e54_line_cuts as e54, e59_pixels_only_learner as e59
from PIL import ImageFont
from ilm import lines, gist
from ilm.eye import Eye
torch.set_num_threads(2); t0=time.time(); log=lambda *m: print(*m,round(time.time()-t0),'s',flush=True)
NE,NN=int(sys.argv[1]),int(sys.argv[2]); G=ROOT/'data/gist'
em={k:pd.read_parquet(G/f'dair-ai_emotion_split_{k}-00000-of-00001.parquet') for k in ('train','validation')}
ag=pd.read_parquet(G/'fancyzhx_ag_news_data_train-00000-of-00001.parquet')
sets=dict(emotion=(em['train'].iloc[:NE],em['validation'].iloc[:1000]),news=(ag.iloc[:NN],ag.iloc[100000:101000]))
font=ImageFont.truetype(str(e59.FONTS/e59.FACES[1][1]),28); other=ImageFont.truetype(str(e54.FONTS/e54.FACES['Public Sans']),28)
eye=Eye(**json.loads((ROOT/'references/evidence/e40_eye_pose/design.json').read_text())['chosen'])
g=gist.Glance(eye)
def render(texts,f):
    L=[gist.wrap(t) for t in texts]; return [lines.render_line(t,f) for ls in L for t in ls],np.repeat(np.arange(len(L)),[len(ls) for ls in L])
def read(texts,f,grow=False,nearest=False,own_gap=False):
    """the words of each passage, by one look at each piece of ink"""
    out=[[] for _ in texts]
    for s in range(0,len(texts),500):
        images,owner=render(texts[s:s+500],f); form,gaps,line=g.look(images,grow=grow,nearest=nearest)
        if grow: STORE.append((s,form,gaps,line,owner)); continue
        gap=lines.space_gap_mixture(gaps[gaps>=0],cap=97) if own_gap else None
        W=g.words(form,gaps,line,gap)
        for k in sorted(W): out[s+owner[k]]+=W[k]
    return out
STORE=[]; train_words={}
for name,(tr,dv) in sets.items():
    if len(tr): STORE.clear(); read(tr.text.tolist(),font,grow=True); train_words[name]=list(STORE)
    log(name,'looked at; forms',len(g.reps))
g.settle(); log('forms',len(g.reps),'cut in two',len(g.parts),'word gap',round(g.gap,2))
res={}
for name,(tr,dv) in sets.items():
    if not len(tr): continue
    P=[[] for _ in range(len(tr))]
    for s,form,gaps,line,owner in train_words[name]:
        W=g.words(form,gaps,line)
        for k in sorted(W): P[s+owner[k]]+=W[k]
    y=tr.label.to_numpy(); layer=gist.Layer(P,y); order=gist.Order(P)
    text_layer=gist.Layer([t.split() for t in tr.text],y); text_order=gist.Order([t.split() for t in tr.text])
    yd=dv.label.to_numpy(); texts=dv.text.tolist()
    t1=time.time(); D=read(texts,font); fast=time.time()-t1
    acc=float(np.mean([layer.read(w)==c for w,c in zip(D,yd)])); acc_text=float(np.mean([text_layer.read(t.split())==c for t,c in zip(texts,yd)]))
    known=float(np.mean([w is not None and w in layer.index for p in D for w in p]))
    U=read(texts,other,nearest=True,own_gap=True); acc_other=float(np.mean([layer.read(w)==c for w,c in zip(U,yd)])); known_other=float(np.mean([w is not None and w in layer.index for p in U for w in p]))
    # the layer of neighbouring pairs: half the passages have their words shuffled before they are drawn
    rng=np.random.default_rng(60); shuf=rng.random(len(texts))<0.5
    mixed=[' '.join(rng.permutation(t.split())) if s else t for t,s in zip(texts,shuf)]
    S=np.array([order.share(w) for w in read(mixed,font)]); St=np.array([text_order.share(t.split()) for t in mixed])
    def best(S,shuf,half=len(texts)//2):
        ths=np.unique(S[:half]); th=ths[int(np.argmax([np.mean((S[:half]<x)==shuf[:half]) for x in ths]))]; return float(np.mean((S[half:]<th)==shuf[half:])),float(th)
    slow={}
    if len(sys.argv)>3:  # the letter-by-letter reader of E54 on a few of the same passages: its time, and the same readout from what it read
        import e47_english as e47, e53_line_reading as e53
        from ilm.reader import Reader, FONT, FONT_INDEX
        if 'RD' not in globals():
            RD=Reader.load(ROOT/'models/reader_en'); vocab=RD.vocab; nv=len(vocab); own=ImageFont.truetype(FONT,28,index=FONT_INDEX)
            protos=lines.prototype_cells(vocab,own); known_=eye.look(protos); printed=protos.reshape(nv,-1).max(1)>0
            uni=np.maximum(RD.mem.unigram[2:2+nv].astype(float),0)*printed; ink_mean=float((protos.reshape(nv,-1).sum(1)/255.0*uni).sum()/uni.sum())
            sample=e47.text_of('train')[:64*60].replace('\n',' '); REF=lines.line_slant([lines.render_line(' '.join(sample[i:i+64].split()),own) for i in range(0,len(sample),64)])
        n_slow=int(sys.argv[3]); t1=time.time(); got=[]
        for t in texts[:n_slow]:
            imgs=[lines.render_line(x,font) for x in gist.wrap(t)]
            _,after=lines.read_lines(imgs,eye,known_,RD.mem,RD.par['eps'],nv,RD.index[' '],e53.WEIGHT,ink_mean,printed,reference=REF,**e54.CHANGED)
            got.append(' '.join(''.join(vocab[x] for x in sg) for sg in after))
        slow=dict(passages=n_slow,seconds_per_passage=(time.time()-t1)/n_slow,accuracy=float(np.mean([text_layer.read(t.split())==c for t,c in zip(got,yd[:n_slow])])),
                  one_pass_accuracy_same_passages=float(np.mean([layer.read(w)==c for w,c in zip(D[:n_slow],yd[:n_slow])])))
    res[name]=dict(letter_by_letter=slow,training_passages=len(tr),classes=int(y.max()+1),from_images=acc,from_text=acc_text,words_known_to_the_learner=known,unseen_face=acc_other,words_known_in_unseen_face=known_other,
                   order_from_images=best(S,shuf),order_from_text=best(St,shuf),seconds_per_passage_one_pass=fast/len(texts),majority=float(np.bincount(yd).max()/len(yd)))
    log(name,json.dumps(res[name]))
print(json.dumps(res,indent=1))
