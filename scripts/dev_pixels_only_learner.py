"""Development (not a registered test; faces and text already used): the two-layer learner given page images only. No character code is given to the learner.
Signs: runs of ink grouped by the eye. Words: the signs between two word gaps. The count system over signs and
over words, joined per word. Labels are used only to measure (a table from the learner's signs to characters)."""
import sys, json, time, collections, numpy as np, torch
ROOT='/home/user/ImagizedLanguageModel'; sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+'/scripts')
import e47_english as e47, e53_line_reading as e53, e54_line_cuts as e54
from PIL import ImageFont
from ilm.eye import Eye
from ilm import lines
from ilm.reader import Reader
torch.set_num_threads(2); t0=time.time()
N=int(sys.argv[1]) if len(sys.argv)>1 else 2**18; FACE=sys.argv[2] if len(sys.argv)>2 else 'Merriweather'; ALIKE=0.97
faces={**{k:str(e53.FONTS/v) for k,v in e53.FACES.items()},**{k:str(e54.FONTS/v) for k,v in e54.FACES.items()}}
font=ImageFont.truetype(faces[FACE],28)
eye=Eye(**json.load(open(ROOT+'/references/evidence/e40_eye_pose/design.json'))['chosen'])
RAW=[]
def wrap(text,width=64):
    out,cur=[],''
    for w in text.split():
        if cur and len(cur)+1+len(w)>width: out.append(cur); cur=w
        else: cur=(cur+' '+w) if cur else w
    if cur: out.append(cur)
    return out
def look_at(t):
    im=lines.render_line(t,font); R=lines.atoms(im,wide=10**9)
    cells=[lines.centred(im[:,a:b]) for a,b in R]; gaps=[-1]+[R[j][0]-R[j-1][1] for j in range(1,len(R))]; RAW.extend(im[:,a:b].copy() for a,b in R)
    lab=[[] for _ in R]
    for i,c in enumerate(t):
        if c==' ': continue
        x0,x1=3+font.getlength(t[:i]),3+font.getlength(t[:i+1]); ov=[max(0.0,min(b,x1)-max(a,x0)) for a,b in R]
        lab[int(np.argmax(ov)) if max(ov)>0 else int(np.argmin([abs((a+b)/2-(x0+x1)/2) for a,b in R]))].append(i)
    return cells,gaps,[''.join(t[i] for i in L) for L in lab],[bool(L) and L[0]>0 and t[L[0]-1]==' ' for L in lab]
def gather(texts):
    C,G,L,B=[],[],[],[]
    for t in texts:
        c,g,l,b=look_at(t); C+=c; G+=g; L+=l; B+=b
    return np.stack(C),np.asarray(G),L,np.asarray(B)
def cluster(cells,reps=None,grow=True,chunk=8192):
    """a piece joins the form it is most like, if at ALIKE or more; otherwise it starts a form"""
    R=[] if reps is None else list(reps); form=np.full(len(cells),-1,np.int64); first=[]
    for s in range(0,len(cells),chunk):
        seen=eye.look(cells[s:s+chunk])
        if R:
            M=eye.match(seen,torch.stack(R)); best=M.max(1); ok=(best.values>=ALIKE).numpy(); form[s:s+chunk][ok]=best.indices.numpy()[ok]
        else: ok=np.zeros(len(seen),bool)
        if grow:
            base=len(R)
            for a in np.flatnonzero(~ok):  # the pieces like nothing so far, one by one
                j=-1
                if len(R)>base:
                    m=eye.match(seen[a:a+1],torch.stack(R[base:]))[0]; k=int(m.argmax()); j=base+k if float(m[k])>=ALIKE else -1
                if j<0: R.append(seen[a]); first.append(s+a); j=len(R)-1
                form[s+a]=j
    return form,R,first
train,val=e47.text_of('train'),e47.text_of('validation')
tr=wrap(train[:N].replace('\n',' ')); te=wrap(val[:65536].replace('\n',' '))
C,G,L,B=gather(tr); print('pieces',len(C),round(time.time()-t0),'s',flush=True)
form,R,first=cluster(C); K=len(R); print('forms',K,round(time.time()-t0),'s',flush=True)
cut=lines.space_gap_mixture(G[G>=0],cap=97); SPACE,UNK=K,K+1
# --- a piece that is two forms the learner already knows, side by side, is those two forms
SPLIT=float(sys.argv[3]) if len(sys.argv)>3 else 0.0
parts={}  # form -> tuple of forms
if SPLIT:
    size=np.bincount(form,minlength=K); width=np.array([RAW[i].shape[1] for i in first]); Rt=torch.stack(R)
    order=np.argsort(width,kind='stable'); solid=np.zeros(K,bool)  # a form is solid until it is shown to be two
    for f in order:
        strip=RAW[first[f]]; w=strip.shape[1]
        if w<8: solid[f]=True; continue
        cand=np.flatnonzero(solid&(width<w)&(size>=3))
        if len(cand)<2: solid[f]=True; continue
        xs=list(range(3,w-2)); halves=np.stack([lines.centred(strip[:,:x]) for x in xs]+[lines.centred(strip[:,x:]) for x in xs])
        M=eye.match(eye.look(halves),Rt[torch.as_tensor(cand)]).numpy(); l,r=M[:len(xs)],M[len(xs):]
        both=np.minimum(l.max(1),r.max(1)); k=int(both.argmax())
        if both[k]>=SPLIT: parts[int(f)]=(int(cand[l[k].argmax()]),int(cand[r[k].argmax()]))
        else: solid[f]=True
    def spell(f):
        return spell(parts[f][0])+spell(parts[f][1]) if f in parts else (f,)
    print('forms shown to be two known forms:',len(parts),'of',K,'; pieces in them:',int(size[list(parts)].sum()) if parts else 0,round(time.time()-t0),'s',flush=True)
    major={f:c.most_common(1)[0][0] for f,c in ((int(f),collections.Counter()) for f in [])}
else:
    spell=lambda f:(f,)
def streams(form,G):
    """the learner's stream of signs with gaps, and its words (tuples of signs between gaps; a line end is a gap)"""
    sp=(G<0)|(G>cut); s=[]; words=[]; cur=[]
    for f,g in zip(form,sp):
        if g:
            if cur: words.append(tuple(cur)); cur=[]
            s.append(SPACE)
        u=spell(int(f)) if f>=0 else (UNK,)
        s.extend(u); cur.extend(u)
    if cur: words.append(tuple(cur))
    return np.asarray(s[1:]+[SPACE],np.int64),words,sp   # every word is followed by its gap
s_tr,w_tr,sp_tr=streams(form,G)
C2,G2,L2,B2=gather(te); form2,_,_=cluster(C2,reps=R,grow=False); s_te,w_te,sp_te=streams(form2,G2)
# measuring only: what the forms are
by=collections.defaultdict(collections.Counter)
for f,l in zip(form,L): by[int(f)][l]+=1
pur=float(np.mean([by[int(f)].most_common(1)[0][0]==l for f,l in zip(form,L)]))
tab=collections.defaultdict(collections.Counter)
for f,g,l,b in zip(form,sp_tr,L,B): tab[(int(f),bool(g))][(l,bool(b) or bool(g and not b and False))]+=1
side=0.0
for f,g,l,b in zip(form2,sp_te,L2,B2):
    c=tab.get((int(f),bool(g)),{}); tot=sum(c.values()); n=c.get((l,bool(b)),0)
    side+= -np.log2(n/(tot+1)) if n else np.log2(tot+1)+8*len(l)+1
chars=sum(len(t)+1 for t in te)
# the learner: the count system over its signs and over its words, joined per word
cutoff=int(len(s_tr)*0.9)
signs=Reader.build(s_tr[:cutoff],[str(i) for i in range(K+2)],s_tr[cutoff:],copy=True,log=lambda m:None)
wv={}; 
for w in w_tr: wv.setdefault(w,len(wv))
NEW=len(wv); wid=lambda W: np.asarray([wv.get(w,NEW) for w in W],np.int64); wt=wid(w_tr); wc=int(len(wt)*0.9)
words=Reader.build(wt[:wc],[str(i) for i in range(NEW+1)],wt[wc:],copy=True,log=lambda m:None)
def bits_of(system,ids):
    f=system._features(ids); p,k=system._copy_features(ids); return system._bits(f,p,k).reshape(-1)
sb=bits_of(signs,np.r_[SPACE,s_te]); wb=bits_of(words,np.r_[wid(w_te[:1]),wid(w_te)])
# per word: its signs and its gap in the sign stream
ends=np.flatnonzero(s_te==SPACE); starts=np.r_[0,ends[:-1]+1]; nwords=min(len(ends),len(wb),len(w_te))
cs=np.concatenate([[0],np.cumsum(sb)]); ok=ends[:nwords]<len(sb)
letter=(cs[np.minimum(ends[:nwords]+1,len(sb))]-cs[starts[:nwords]])[ok]; wbits=wb[:nwords][ok]; known=(wid(w_te)[:nwords]!=NEW)[ok]
true_chars=None
# characters of the words scored: from labels (measuring only)
piece_word=np.cumsum(sp_te)-1; ch_per_word=np.bincount(piece_word,weights=[len(l) for l in L2],minlength=len(w_te))[:nwords][ok]+1
tot_chars=float(ch_per_word.sum())
res=dict(N=N,face=FACE,pieces=int(len(C)),forms=K,purity=pur,words_distinct=NEW,unknown_test_pieces=float((form2<0).mean()),new_words=float((~known).mean()),test_words=int(ok.sum()),test_characters=int(tot_chars),
         side_table_bits_per_char=float(side/chars),signs_alone=float(letter.sum()/tot_chars))
for a in (0.1,0.2,0.3):
    res[f'signs and words joined a={a}']=float((-np.log2((1-a)*np.where(known,2.0**(-wbits),0)+a*2.0**(-letter))).sum()/tot_chars)
# the same learner given the text itself (character codes), same N
vocab=sorted(set(''.join(tr))|{' '}); ix={c:i for i,c in enumerate(vocab)}; OTHER=len(vocab); enc=lambda T: np.asarray([ix.get(c,OTHER) for t in T for c in t+' '],np.int64)
ctr=enc(tr); cc=int(len(ctr)*0.9); L1=Reader.build(ctr[:cc],vocab+['?'],ctr[cc:],copy=True,log=lambda m:None)
Wt=[w for t in tr for w in t.split(' ')]; tv={}
for w in Wt: tv.setdefault(w,len(tv))
TN=len(tv); tw=lambda W: np.asarray([tv.get(w,TN) for w in W],np.int64); twt=tw(Wt); tc=int(len(twt)*0.9); L2w=Reader.build(twt[:tc],[str(i) for i in range(TN+1)],twt[tc:],copy=True,log=lambda m:None)
cte=enc(te); lb=bits_of(L1,np.r_[ix[' '],cte]); Wte=[w for t in te for w in t.split(' ')]; wb2=bits_of(L2w,np.r_[tw(Wte[:1]),tw(Wte)])
e2=np.flatnonzero(cte==ix[' ']); s2=np.r_[0,e2[:-1]+1]; n2=min(len(e2),len(wb2)); ok2=e2[:n2]<len(lb); cs2=np.concatenate([[0],np.cumsum(lb)])
l2=(cs2[np.minimum(e2[:n2]+1,len(lb))]-cs2[s2[:n2]])[ok2]; k2=(tw(Wte)[:n2]!=TN)[ok2]; ch2=float((e2[:n2]-s2[:n2]+1)[ok2].sum())
res['from the text: letters alone']=float(l2.sum()/ch2)
for a in (0.1,0.2,0.3): res[f'from the text: joined a={a}']=float((-np.log2((1-a)*np.where(k2,2.0**(-wb2[:n2][ok2]),0)+a*2.0**(-l2))).sum()/ch2)
res['seconds']=round(time.time()-t0); print(json.dumps(res,indent=1))
