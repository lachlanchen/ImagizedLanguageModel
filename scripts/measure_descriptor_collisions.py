"""Which training-vocabulary words share the English reader's per-word input?

`Print.descriptor` (ilm/visual_lm/passage_selector.py) gives the reader the
first letter, last letter and four bin means of coarse 8x8 letter ink plus the
length. Group the 73,694 words of the training document-frequency table by that
exact 385-dimensional vector. Usage:
    python3 scripts/measure_descriptor_collisions.py references/evidence/ilm_theory_descriptor_collisions.json
Requires the Noto Sans CJK face used by the released model.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ilm.visual_lm.passage_selector import Print, ALPHABET, MAX_WORD
face = Print()
df = face.df
def ids(w): return tuple(ALPHABET.index(c)+1 for c in w)
words = [w for w in df if w and all(c in ALPHABET for c in w) and len(w) <= MAX_WORD]
print("eligible vocabulary", len(words), "of", len(df))
# Exact coarse-letter distinctness
co = face.coarse[1:]
print("distinct coarse letter vectors:", len({c.tobytes() for c in co}), "of 52")
def groups(form):
    g = collections.defaultdict(list)
    for w in words:
        v = form(w)
        d = face.descriptor(ids(v))
        g[np.round(d, 5).tobytes()].append(w)
    return [sorted(x) for x in g.values() if len(x) > 1]
out = {}
for name, form in [("lowercase", lambda w: w), ("capitalized", lambda w: w[:1].upper()+w[1:])]:
    gs = groups(form)
    cw = sorted({w for g in gs for w in g})
    mass = sum(df[w] for w in cw); tot = sum(df[w] for w in words)
    bylen = collections.Counter(len(w) for w in cw)
    out[name] = dict(colliding_classes=len(gs), colliding_words=len(cw), vocabulary=len(words),
        df_weighted_fraction=mass/tot, by_length=dict(sorted(bylen.items())),
        examples=sorted(gs, key=lambda g: -sum(df[w] for w in g))[:25])
    print(name, len(gs), "classes", len(cw), "words", f"{mass/tot:.4%} df-mass", dict(sorted(bylen.items())))
    print("  top:", out[name]["examples"][:12])
# check: are all collisions within-bin permutations?
def bins(n):
    r=[]
    for b in range(4):
        s=b*n//4; r.append((s, max(s+1,(b+1)*n//4)))
    return r
def canon(w):
    n=len(w); key=[w[0], w[-1], n]
    for s,e in bins(n): key.append("".join(sorted(w[s:e])))
    return tuple(key)
nonperm=[g for g in groups(lambda w:w) if len({canon(w) for w in g})>1]
out["lowercase"]["classes_not_explained_by_within_bin_permutation"]=nonperm[:20]
out["lowercase"]["count_not_explained_by_within_bin_permutation"]=len(nonperm)
print("not explained by within-bin permutation:", len(nonperm), nonperm[:10])
fontsha=hashlib.sha256(open("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","rb").read()).hexdigest()
out["font"]=dict(path="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", sha256=fontsha, package="fonts-noto-cjk 1:20230817+repack1-3")
out["weight_note"]="df = number of the 96 training books containing the lowercase word (models/optical_passage_selector/document_frequency.json); not token frequency"
out["rounding"]="descriptors grouped after rounding to 1e-5"
json.dump(out, open(sys.argv[1],"w"), indent=1)
