"""Fit the shared optical subject address on the frozen natural split training cohort."""

import os
import resource

if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 6*1024**3 if hard == resource.RLIM_INFINITY else min(hard, 6*1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

from collections import Counter
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import string
from tempfile import TemporaryDirectory
import time
import unicodedata
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ilm.visual_lm.natural_reason import CELL, picture
from ilm.visual_lm.subject_pointer import BANKS, DIM, PicturedSubjectWriter, candidates, describe, design, feature_indices
from scripts.fit_visual_clause_split import alignment, digest, family
from scripts.natural_reason_data import ROOT, word

NAME = "pictured_subject_pointer"
WORK = ROOT / "artifacts" / NAME / "training"
MODEL = ROOT / "models" / NAME
FIT = ROOT / "references/evidence" / NAME / "fit.json"
PARENT = ROOT / "artifacts/visual_clause_split/training"
RULES = ROOT / "models/visual_clause_split/operations.zip"
PARENT_FIT = ROOT / "references/evidence/visual_clause_split/fit.json"
TRAIN = ROOT / "data/wiki_split_source/train.tsv.zip"
L2 = 0.0001
ITERATIONS = 45
BLOCK = 128


def store(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def positives(src, splice, opening):
    """All occurrences of the longest matched prefix of the inserted opening."""
    window = max(0, splice-32)
    for size in range(min(4,len(opening),splice), 0, -1):
        addresses = [(i,i+size) for i in range(window,splice-size+1)
                     if src[i:i+size] == opening[:size]]
        if addresses:
            return addresses
    return []


class Block:
    def __init__(self, items):
        self.X = design(np.concatenate([x for x,_ in items]))
        self.length = np.array([len(x) for x,_ in items])
        self.start = np.cumsum(self.length) - self.length
        self.positive = np.concatenate([y for _,y in items])
        self.plength = np.array([np.count_nonzero(y) for _,y in items])
        self.pstart = np.cumsum(self.plength) - self.plength
        assert self.plength.min() >= 1

    @staticmethod
    def normalize(scores, start, length):
        mx = np.maximum.reduceat(scores, start)
        exp = np.exp(scores - mx.repeat(length))
        total = np.add.reduceat(exp, start)
        return exp / total.repeat(length), mx + np.log(total)

    def loss_gradient(self, weights):
        scores = self.X @ weights
        errors, partition = self.normalize(scores, self.start, self.length)
        posterior, good_partition = self.normalize(scores[self.positive], self.pstart, self.plength)
        errors[self.positive] -= posterior
        return float((partition - good_partition).sum()), self.X.T @ errors

    def decisions(self, weights):
        scores = self.X @ weights
        picks = np.array([start + scores[start:start+size].argmax()
                          for start,size in zip(self.start,self.length,strict=True)])
        return picks, int(self.positive[picks].sum())


def objective(blocks, n, weights):
    loss = 0.
    grad = np.zeros_like(weights)
    for block in blocks:
        value, gradient = block.loss_gradient(weights)
        loss += value
        grad += gradient
    return loss/n + 0.5*L2*np.dot(weights,weights), grad/n + L2*weights


def collect(tmp, caps, parent):
    with gzip.open(PARENT/"word_hashes.jsonl.gz","rb") as f:
        ids = {bytes.fromhex(s.decode().strip()):i for i,s in enumerate(f,1)}
    word_ids, descriptors, spell = {}, {}, {}
    def encode(t):
        if t not in word_ids:
            i = ids[sha256(word(t)).digest()]
            word_ids[t] = i
            spell.setdefault(i,t)
        return word_ids[t]

    blocks, pending, probe = [], [], []
    counts = Counter()
    row_hash = sha256()
    rows = 0
    with gzip.open(PARENT/"rows.jsonl.gz","rt") as ledger, ZipFile(TRAIN) as z, z.open("train.tsv") as raw, \
            gzip.open(tmp/"fit_rows.jsonl.gz","wt") as out:
        upstream_row = 0
        for record in map(json.loads,ledger):
            rows += 1
            while upstream_row < record["release_row"]:
                line = next(raw)
                upstream_row += 1
            source, target = line.rstrip(b"\r\n").split(b"\t",1)
            key = sha256(line.rstrip(b"\r\n")).digest()
            assert key.hex() == record["row_sha256"] and family(source.decode()).hex() == record["family"]
            assert rows == record["rank"]
            row_hash.update(key)
            if record["status"] != "eligible":
                counts["ineligible_parent_"+record["status"]] += 1
                continue
            src_tokens = source.decode().split()
            src = [encode(w) for w in src_tokens]
            parts = [s.split() for s in target.decode().split("<::::>")]
            left,right = [[encode(w) for w in seq] for seq in parts]
            why, cut = alignment(src, left+[0]+right)
            assert why == "eligible"
            i,b,mid = cut
            assert i == record["splice"] and b-i == record["consumed"] and mid == record["literal"]
            opening = mid[mid.index(0)+1:]
            if not opening:
                counts["opening_entirely_from_suffix"] += 1
                continue
            good = positives(src,i,opening)
            if not good:
                counts["no_matching_opening"] += 1
                continue
            width = good[0][1]-good[0][0]
            first = parts[1][0]
            if (width == 1 and len(word(first)) == CELL**2 and len(first) == 1
                    and (unicodedata.category(first).startswith("P") or first in string.punctuation)):
                counts["one_cell_punctuation_only"] += 1
                continue
            for idx,t in zip(src,src_tokens,strict=True):
                if idx not in descriptors:
                    descriptors[idx] = describe(word(t),caps)
            spans = candidates(i)
            positive = set(good)
            labels = np.array([s in positive for s in spans])
            assert labels.sum() == len(good)
            pending.append((feature_indices([descriptors[idx] for idx in src],i), labels))
            if len(pending) == BLOCK:
                blocks.append(Block(pending))
                pending = []
            out.write(json.dumps(dict(rank=rows,sha=key.hex(),source_ids=src,splice=i,
                                      opening=opening[:4],positive=good),separators=(",",":"))+"\n")
            if len(probe) < 128:
                probe.append((rows,src,i,good))
            counts["supervised"] += 1
            counts["allowed_addresses"] += len(spans)
            counts["positive_addresses"] += len(good)
            counts["rows_with_multiple_positives"] += int(len(good)>1)
    if pending:
        blocks.append(Block(pending))
    assert rows == 100000 and row_hash.hexdigest() == parent["training"]["ordered_row_digest"]
    assert counts["supervised"]+counts["opening_entirely_from_suffix"]+counts["no_matching_opening"]+counts["one_cell_punctuation_only"] == parent["training"]["outcomes"]["eligible"]
    idx = sorted(descriptors)
    np.savez_compressed(tmp/"word_features.npz", ids=idx, descriptors=np.asarray([descriptors[i] for i in idx], dtype=np.int32))
    return blocks,counts,probe,spell,descriptors


def png_image(src):
    with BytesIO() as f:
        picture(src).save(f, format="PNG", compress_level=1)
        with Image.open(BytesIO(f.getvalue())) as image:
            return image.copy()


def verify(tmp, caps, triggers, weights, probe, spell, descriptors):
    arms = {arm:PicturedSubjectWriter(tmp,arm) for arm in ("literal","first","pointer")}
    assert np.array_equal(weights,arms["pointer"].weights)
    report=Counter()
    sample=None
    for rank,ids,cut,good in probe:
        src = [word(spell[i]) for i in ids]
        im = png_image(src)
        spans, logits = arms["pointer"].score_spans(im,cut)
        reference = design(feature_indices([descriptors[i] for i in ids],cut)) @ weights
        assert spans == list(candidates(cut)) and np.array_equal(logits, reference)
        assert all(s in spans for s in good)
        report["raw_logit_candidates_replayed"] += len(spans)
        groups, base = arms["literal"].answer(im)
        dec = base["literal_decision"]
        suffix = len(src)-dec["splice"]-dec["consumed"] if dec["split"] else 0
        inserted = len(groups[1])-suffix if dec["split"] else 0
        trigger = bool(inserted and sha256(groups[1][0]).hexdigest() in triggers)
        assert base["triggered"] == trigger and base["selected_span"] is None
        report["training_pngs"]+=1
        report["triggered_training_pngs"]+=trigger
        for arm in ("first","pointer"):
            ans,md=arms[arm].answer(im)
            assert md["literal_decision"]==dec and md["triggered"]==trigger
            if not trigger:
                assert ans==groups and md["selected_span"] is None
                continue
            a,b=md["selected_span"]
            s=md["splice"]
            assert (a,b) in candidates(s)
            assert ans==[groups[0],src[a:b]+groups[1][1:]]
            if arm=="first":
                assert (a,b)==(max(0,s-32),min(s,max(0,s-32)+2))
            else:
                addresses,raw=arms[arm].score_spans(im,s)
                assert (a,b)==addresses[int(np.argmax(raw))]
                if sample is None:
                    sample=dict(training_rank=rank,splice=s,address=[a,b],candidate_count=len(raw))
    if not report["triggered_training_pngs"]:
        raise ValueError("No exercised literal trigger in the training PNG replay")
    return dict(**report,first_trigger=sample)


def run(stage):
    start=time.monotonic()
    tmp=stage/"pictured_subject_pointer"
    tmp.mkdir()
    (stage/"visual_clause_split").symlink_to(RULES.parent,target_is_directory=True)
    paths=[ROOT/"references/pictured_subject_pointer_protocol.md",Path(__file__).resolve(),
           ROOT/"ilm/visual_lm/subject_pointer.py",ROOT/"ilm/visual_lm/clause_split.py",
           ROOT/"scripts/fit_visual_clause_split.py",ROOT/"scripts/natural_reason_data.py",
           ROOT/"ilm/visual_lm/natural_reason.py",ROOT/"ilm/visual_lm/optical_rewrite.py",
           PARENT_FIT,RULES,TRAIN,PARENT/"rows.jsonl.gz",PARENT/"word_hashes.jsonl.gz"]
    bindings={str(p.relative_to(ROOT)):digest(p) for p in paths}
    parent=json.loads(PARENT_FIT.read_bytes())
    assert digest(PARENT_FIT)=="01786c99b4b76b4547aacf9e19335470fedf26b23687f55a4aba4a64f0321ed2"
    assert digest(TRAIN)==parent["upstream_sha256"]["train.tsv.zip"] and digest(RULES)==parent["weights"]
    for n in ("rows.jsonl.gz","word_hashes.jsonl.gz"):
        assert digest(PARENT/n)==parent["private_training_files"][n]
    reg=dict(bindings=bindings,banks=BANKS,l2=L2,iterations=ITERATIONS,
             objective="Mean negative log probability mass of all longest equivalent openings plus half L2 squared weight norm.",
             training="All eligible examples and all spans, deterministic zero initialization, full-batch L-BFGS-B, no sampling.",
             trigger="First post-break literal operation item must match the frozen bitmap of He, She, It or They.",
             tie="Earliest start then shortest width; first maximum individual raw logit.",
             first_control="First two available words of the preceding 32-word interval.",
             opening_limit="Stop at the end of the inserted middle when matching the first four words.",
             punctuation="Exclude a longest target of one one-cell Unicode punctuation or ASCII punctuation token.")
    regfile=WORK/"registration.json"
    encoded=json.dumps(reg,indent=2)+"\n"
    if regfile.exists():
        assert regfile.read_text()==encoded
    else:
        (stage/"registration.json").write_text(encoded)
        (stage/"registration.json").replace(regfile)
    caps={sha256(word(c)).digest() for c in string.ascii_uppercase}
    triggers={sha256(word(t)).hexdigest() for t in ("He","She","It","They")}
    blocks,counts,probe,spell,desc=collect(tmp,caps,parent)
    n=counts["supervised"]
    print(f"Frozen {n} training rows, {counts['allowed_addresses']} candidates, {counts['positive_addresses']} positives",flush=True)
    zero=np.zeros(DIM)
    # Check a directional derivative for the actual multi-positive objective before fitting.
    block=next(b for b in blocks if b.plength.max()>1)
    rng=np.random.default_rng(261209)
    base=rng.normal(0,.015,DIM)
    direction=rng.normal(0,.1,DIM)
    fun=lambda w:objective([block],len(block.length),w)
    _,g=fun(base)
    eps=1e-5
    difference=abs((fun(base+eps*direction)[0]-fun(base-eps*direction)[0])/(2*eps)-g@direction)
    assert difference < 1e-6
    init=objective(blocks,n,zero)[0]
    begin=time.monotonic()
    res=minimize(lambda w:objective(blocks,n,w),zero,jac=True,method="L-BFGS-B",
                 options=dict(maxiter=ITERATIONS,ftol=1e-10,gtol=1e-6,maxcor=8))
    if not np.isfinite(res.fun) or res.fun>=init or res.status not in (0,1):
        raise ValueError(str(res.message))
    elapsed=time.monotonic()-begin
    np.savez_compressed(tmp/"pointer.npz",schema=1,weights=res.x,
                        capitals=sorted(v.hex() for v in caps),triggers=sorted(triggers),literal_model=parent["weights"])
    restored=PicturedSubjectWriter(tmp,"pointer")
    pre=post=0
    for b in blocks:
        orig,acc=b.decisions(res.x)
        again,check=b.decisions(restored.weights)
        assert np.array_equal(orig,again) and acc==check
        pre+=b.decisions(zero)[1]
        post+=acc
    verification=verify(tmp,caps,triggers,res.x,probe,spell,desc)
    private={f:digest(tmp/f) for f in ("fit_rows.jsonl.gz","word_features.npz")}
    receipt=dict(registration=digest(regfile),bindings=bindings,cohort_rows=100000,counts=counts,
                 structural_parent_eligible=parent["training"]["outcomes"]["eligible"],parameters=DIM,
                 objective_initial=init,objective_final=float(res.fun),iterations=int(res.nit),
                 objective_calls=int(res.nfev),optimizer_stop=str(res.message),training_initial_top1=pre,
                 training_fitted_top1=post,training_restore_decisions=n,gradient_check_absolute_error=difference,
                 fitted_seconds=elapsed,elapsed_seconds=time.monotonic()-start,weights=digest(tmp/"pointer.npz"),
                 restore=verification,private=private,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],cpu_count=len(os.sched_getaffinity(0)),
                 supervision="Exact repeated revision opening is a subject surrogate; grammatical roles were not annotated.")
    store(tmp/"fit.json",receipt)
    for f in private:
        (tmp/f).replace(WORK/f)
    (tmp/"pointer.npz").replace(MODEL/"pointer.npz")
    (tmp/"fit.json").replace(FIT)
    print(json.dumps({k:receipt[k] for k in ("iterations","optimizer_stop","objective_initial","objective_final","training_fitted_top1","elapsed_seconds","peak_rss_kib")}),flush=True)


if __name__=="__main__":
    for path in (MODEL,WORK,FIT.parent):
        path.mkdir(parents=True,exist_ok=True)
    lock=os.open(WORK,os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if FIT.exists():
            raise FileExistsError("The pointer fit is already frozen")
        with TemporaryDirectory(dir=WORK) as temp, threadpool_limits(limits=2):
            run(Path(temp))
    finally:
        os.close(lock)
