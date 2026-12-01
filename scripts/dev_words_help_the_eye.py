"""Development (not a registered test; faces and passage already used): does the word layer help the eye?
Pages of 24 lines wrapped at spaces, read by the line reader of E54 with and without the joined model of E57
inside its search; clean lines, and the heavy level of E56's camera."""
import sys, json, time, numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import e47_english as e47, e53_line_reading as e53, e54_line_cuts as e54, e55_page_image as e55, e56_camera_page as e56
from PIL import ImageFont
from ilm.eye import Eye
from ilm.reader import Reader, FONT, FONT_INDEX
from ilm import lines
from ilm.visual_lm.ptlm_memory import RunMemory
torch.set_num_threads(2); t0=time.time()
SHARE=float(sys.argv[1]); NAMES=sys.argv[2:]
reader=Reader.load(ROOT/'models/reader_en'); vocab=reader.vocab; n=len(vocab); space,eps=reader.index[' '],reader.par['eps']
test,train=e47.text_of('test'),e47.text_of('train')
index={}
for w in train.split(' '): index.setdefault(w,len(index))
wmem=RunMemory.build([np.array([index[w] for w in train.split(' ')],np.int64)+2],len(index)+3).modified_kn(prune_orders=())
WORDS=dict(index=index,mem=wmem,share=SHARE,vocab=vocab)
eye=Eye(**json.loads((ROOT/'references/evidence/e40_eye_pose/design.json').read_text())['chosen'])
own=ImageFont.truetype(FONT,28,index=FONT_INDEX); protos=lines.prototype_cells(vocab,own); known=eye.look(protos); printed=protos.reshape(n,-1).max(1)>0
uni=np.maximum(reader.mem.unigram[2:2+n].astype(float),0)*printed; ink_mean=float((protos.reshape(n,-1).sum(1)/255.0*uni).sum()/uni.sum())
sample=train[:64*60].replace('\n',' '); own_lines=[' '.join(sample[i:i+64].split()) for i in range(0,len(sample),64)]
REF=lines.line_slant([lines.render_line(t,own) for t in own_lines]); OWN=float(np.median([lines.own_letter_height(own,t) for t in own_lines]))
SENSE=lines.sense_of_first_lines(eye,known,reader.mem,eps,n,space,e53.WEIGHT,ink_mean,dirt=e56.DIRT)
def wrap(text,width=64):
    out,cur=[],''
    for w in text.split():
        if cur and len(cur)+1+len(w)>width: out.append(cur); cur=w
        else: cur=(cur+' '+w) if cur else w
    return out+[cur]
truth=wrap(test[7000*64:7000*64+2400].replace('\n',' '))[:24]; total=sum(len(t) for t in truth)
score=lambda R: round(1-sum(e53.distance(t,''.join(vocab[x] for x in sg)) for t,sg in zip(truth,R))/total,4)
faces={**{k:str(e55.FONTS/v) for k,v in e55.FACES.items()},**{k:str(e54.FONTS/v) for k,v in e54.FACES.items()}}
print('word memory',len(index),round(time.time()-t0),'s',flush=True)
for name in NAMES:
    out={}
    imgs=[lines.render_line(t,ImageFont.truetype(faces[name],28)) for t in truth]
    for tag,w in (('letters',None),('with words',WORDS)):
        f,a=lines.read_lines(imgs,eye,known,reader.mem,eps,n,space,e53.WEIGHT,ink_mean,printed,reference=REF,words=w,**e54.CHANGED); out['clean '+tag]=(score(f),score(a))
    page=e55.page_image(truth,ImageFont.truetype(faces[name],36),36); gray=e56.camera(page,seed=3,**e56.LEVELS['heavy'])
    got=lines.photograph_to_lines(gray,OWN,eye,known,SENSE)
    if len(got)==len(truth):
        for tag,w in (('letters',None),('with words',WORDS)):
            f,a=lines.read_lines(got,eye,known,reader.mem,eps,n,space,e53.WEIGHT,ink_mean,printed,reference=REF,dirt=e56.DIRT,words=w,**e54.CHANGED); out['heavy '+tag]=(score(f),score(a))
    print(name,out,round(time.time()-t0),'s',flush=True)
