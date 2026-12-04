"""Independent surface-first count interpolation and clamped reveal replay, original FIT only."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import gzip
from hashlib import sha256
from itertools import islice, product
import json
import math
import os
from pathlib import Path
from time import perf_counter, process_time
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ilm import derivative_ink as ink
from ilm import masked_count_definition as deployed
from scripts.etym import affix_definition_data as data


def fixture():
    """Enumerate all histories of a rational three-slot infiller with branching order."""
    def probability_a(canvas,j):
        if j==0:
            return Q(3,5)
        if j==1:
            if canvas[2] is not None:
                return Q(4,5) if canvas[2]=="a" else Q(1,5)
            return {"a":Q(9,10),"b":Q(11,20),None:Q(1,2)}[canvas[0]]
        if canvas[1] is not None:
            return Q(2,3) if canvas[1]=="a" else Q(1,3)
        return {"a":Q(11,20),"b":Q(9,10),None:Q(1,2)}[canvas[0]]

    def choose(canvas,mode):
        blanks = [i for i,x in enumerate(canvas) if x is None]
        if mode=="left":
            return blanks[0]
        return max(blanks,key=lambda j:max(probability_a(canvas,j),1-probability_a(canvas,j)))

    sums = {}
    for policy in ("infill","left"):
        results, orders = {},set()
        def walk(canvas,mass,trace):
            if None not in canvas:
                assert tuple(canvas) not in results
                results[tuple(canvas)] = mass
                orders.add(tuple(trace))
                return
            j = choose(canvas,policy)
            p = probability_a(canvas,j)
            for ch,w in (("a",p),("b",1-p)):
                child = canvas.copy()
                child[j] = ch
                walk(child,mass*w,[*trace,j])
        walk([None]*3,Q(1),[])
        for target in product("ab",repeat=3):
            canvas,score = [None]*3,Q(1)
            while None in canvas:
                j = choose(canvas,policy)
                prob = probability_a(canvas,j)
                score *= prob if target[j]=="a" else 1-prob
                canvas[j] = target[j]
            assert score==results[target]
        assert sum(results.values())==1 and len(results)==8
        sums[policy] = dict(orders=sorted(orders),point_masses={"".join(x):str(p) for x,p in results.items()})
    assert len(sums["infill"]["orders"])==2 and len(sums["left"]["orders"])==1
    assert sums["infill"]["point_masses"]!=sums["left"]["point_masses"]
    # An independent two-slot tree with strictly modal choices at both greedy steps.
    greedy = Q(3,5)*Q(3,5)
    other = Q(2,5)*Q(19,20)
    assert greedy<other and Q(3,5)>Q(2,5) and Q(19,20)>Q(1,20)
    return dict(exhaustive=sums,greedy_complete_mass=str(greedy),alternative_complete_mass=str(other))


class Tables:
    def __init__(self, state):
        self.words = tuple(bytes.fromhex(s) for s in state["words"])
        self.lengths = {scope:dict(row) for scope,row in state["lengths"]}
        # Map negative source actions via a dictionary; indices below never wrap.
        self.tables = {}
        for key,pairs in state["tables"]:
            addresses,counts = np.asarray(pairs,dtype=np.int64).T
            self.tables[tuple(key)] = addresses,counts,int(counts.sum())


class Oracle:
    """Push counts onto visible surfaces before updating any context distribution."""
    def __init__(self,tables,fields,codes):
        self.tab = tables
        encode = lambda w:bytes(codes[c] for c in w)
        self.affix = encode(fields["affix"]).hex()
        base,head = encode(fields["base"]),encode(fields["head"])
        gloss = [encode(w) for w in fields["base_gloss"].split()]
        self.words = sorted({base,head,*gloss,*tables.words})
        self.ids = {w:i for i,w in enumerate(self.words)}
        self.actions = {w:i for i,w in enumerate(tables.words)}
        for i in reversed(range(len(gloss))):
            self.actions[gloss[i]] = -3-i
        self.actions[head],self.actions[base] = -2,-1
        dest = [self.ids[w] for w in tables.words]
        self.addresses = np.array(dest,dtype=np.intp)
        self.copies = [self.ids[base],self.ids[head],*(self.ids[w] for w in gloss)]
        self.projected = {}
        self.confidence = {}

    def project(self,key):
        if key not in self.projected:
            table = self.tab.tables.get(key)
            if table is None:
                self.projected[key] = None
            else:
                actions,counts,total = table
                valid = actions >= -len(self.copies)
                a = actions[valid]
                surface = np.empty(len(a),dtype=np.intp)
                literals = a>=0
                surface[literals] = self.addresses[a[literals]]
                surface[~literals] = np.asarray(self.copies)[-1-a[~literals]]
                self.projected[key] = surface,counts[valid],total
        return self.projected[key]

    def update(self,prior,key):
        row = self.project(key)
        if row is None:
            return prior
        indices,counts,total = row
        next_dist = 8*prior
        np.add.at(next_dist,indices,counts)
        return next_dist/(total+8)

    def lengths(self):
        def vector(scope):
            row = self.tab.lengths.get(scope,{})
            return np.array([row.get(i,0) for i in range(1,48)],dtype=np.float64)
        prior = vector("")
        local = vector(self.affix)
        return (local+8*prior/prior.sum())/(8+local.sum())

    def context(self,canvas,j):
        def name(x):
            return None if x is None else self.actions.get(x,"unseen")
        return (len(canvas),j,name(canvas[j-1]) if j else "begin",
                name(canvas[j+1]) if j+1<len(canvas) else "end")

    def posterior(self,ctx):
        length,j,left,right = ctx
        indices,n,root_total = self.project(("root",""))
        prior = np.bincount(indices,weights=n,minlength=len(self.words))/root_total
        prior = self.update(prior,("root",self.affix))
        def scoped(p,part,*args):
            p = self.update(p,(part,"",*args))
            return self.update(p,(part,self.affix,*args))
        prior = scoped(prior,"position",length,j)
        neighbours = []
        if left is not None:
            neighbours.append(scoped(prior,"left",left))
        if right is not None:
            neighbours.append(scoped(prior,"right",right))
        if len(neighbours)==2:
            prior = scoped((neighbours[0]+neighbours[1])/2,"both",left,right)
        elif neighbours:
            prior = neighbours[0]
        result = prior/prior.sum()
        return result

    def select(self,canvas,mode,session,counts,errors):
        values = []
        for j,w in enumerate(canvas):
            if w is not None:
                continue
            ctx = self.context(canvas,j)
            if ctx not in self.confidence:
                p = self.posterior(ctx)
                other = session.posterior(canvas,j)
                errors["slot_mass"] = max(errors["slot_mass"],float(np.max(np.abs(p-other))))
                errors["unit_mass"] = max(errors["unit_mass"],abs(float(p.sum())-1))
                if not np.isfinite(p).all() or float(p.min())<0:
                    raise ValueError("Invalid independent surface law")
                counts["slots_checked"] += 1
                counts["surface_masses"] += len(p)
                self.confidence[ctx] = float(p.max())
            values.append((self.confidence[ctx],-j))
            if mode=="left":
                break
        _,minus_j = max(values)
        pos = -minus_j
        return pos,self.posterior(self.context(canvas,pos))


def compare_page(model,tables,row,codes,counts,errors):
    png = ink.source(*(row[k] for k in ink.FIELDS))
    if sha256(png).hexdigest()!=row["source"]:
        raise ValueError("FIT source PNG mismatch")
    session = model.session(png)
    law = Oracle(tables,ink.read_source(png),codes)
    if tuple(law.words)!=session.surfaces:
        raise ValueError("Candidate surface sets differ")
    lp = law.lengths()
    measured = session.lengths()
    errors["length_mass"] = max(errors["length_mass"],float(np.abs(lp-measured).max()),abs(float(lp.sum())-1))
    for mode in ("infill","left"):
        for text in row["definitions"]:
            target = ink.read_answer(ink.answer(text)).split()
            words = [bytes(codes[c] for c in w) for w in target]
            length = len(words)
            if not 1<=length<=47:
                counts[mode+"_length_excluded"] += 1
                assert math.isinf(model.score(png,words,mode))
                continue
            deployed_bits = model.score(png,words,mode)
            bits = -math.log2(lp[length-1]) if lp[length-1] else math.inf
            canvas = [None]*length
            while math.isfinite(bits) and None in canvas:
                pos,p = law.select(canvas,mode,session,counts,errors)
                actual_j, _ = session.select(canvas,mode)
                if actual_j != pos:
                    counts[mode+"_independent_slot_disagreements"] += 1
                    gap = float(p.max()-law.posterior(law.context(canvas,actual_j)).max())
                    errors["competing_slot_confidence_gap"] = max(errors["competing_slot_confidence_gap"],gap)
                counts[mode+"_clamped_decisions"] += 1
                index = law.ids.get(words[pos])
                mass = 0. if index is None else p[index]
                if mass == 0:
                    bits = math.inf
                    break
                bits -= math.log2(mass)
                canvas[pos] = words[pos]
            if math.isinf(bits)!=math.isinf(deployed_bits):
                raise ValueError("Target support differs")
            # A separate replay fixes only the production-selected slots. This
            # isolates probability arithmetic if an exact or near slot tie sends
            # the independently recomputed policy down a different branch.
            fixed_bits = -math.log2(lp[length-1]) if lp[length-1] else math.inf
            visible = [None]*length
            while math.isfinite(fixed_bits) and None in visible:
                j,_ = session.select(visible,mode)
                idx = law.ids.get(words[j])
                value = 0. if idx is None else law.posterior(law.context(visible,j))[idx]
                if value == 0:
                    fixed_bits = math.inf
                    break
                fixed_bits -= math.log2(value)
                visible[j] = words[j]
            if math.isinf(fixed_bits)!=math.isinf(deployed_bits):
                raise ValueError("Support differs on the deployed slot path")
            if math.isfinite(fixed_bits):
                errors[mode+"_same_path_bits"] = max(errors[mode+"_same_path_bits"],abs(fixed_bits-deployed_bits))
            counts[mode+"_senses"] += 1
            if math.isinf(bits):
                counts[mode+"_support_gaps"] += 1
            else:
                errors[mode+"_stopped_bits"] = max(errors[mode+"_stopped_bits"],abs(bits-deployed_bits))
        n = int(lp.argmax())+1
        canvas = [None]*n
        actual = model.predict(png,mode)
        for event in actual["trace"]:
            j,p = law.select(canvas,mode,session,counts,errors)
            k = int(p.argmax())
            counts[mode+"_free_decisions"] += 1
            if event["position"]!=j or event["key"]!=law.words[k].hex():
                counts[mode+"_free_trace_differences"] += 1
            errors["free_modal_probability"] = max(errors["free_modal_probability"],abs(event["probability"]-float(p[k])))
            canvas[j] = law.words[k]
        letters = {idx:ch for ch,idx in codes.items()}
        out = " ".join("".join(letters[c] for c in w) for w in canvas)
        counts[mode+"_matching_free_records"] += int(ink.answer(out)==actual["png"] and out==actual["text"] and
              (actual["stop"],actual["length"],actual["planned_length"])==("length_complete",n,n))
        errors["predicted_length_probability"] = max(errors["predicted_length_probability"],abs(lp[n-1]-actual["length_probability"]))
    return row["source"]


def fresh_cli(model,row):
    page = ink.source(*(row[k] for k in ink.FIELDS))
    assert sha256(page).hexdigest()==row["source"]
    records = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = folder/"source.png"
        source.write_bytes(page)
        for mode in ("infill","left"):
            expected = model.predict(page,mode)
            native = expected.pop("png")
            out = folder/mode
            start = perf_counter()
            stdout = subprocess.check_output([sys.executable,"-m","scripts.write_masked_count_definition",
                                               str(source),"--mode",mode,"--out-dir",str(out)])
            elapsed = perf_counter()-start
            receipt = json.loads((out/"answer.json").read_bytes())
            assert receipt==json.loads(stdout) and receipt["image_sha256"]==row["source"]
            assert (out/"answer.png").read_bytes()==native and receipt["answer_sha256"]==sha256(native).hexdigest()
            assert all(receipt[k]==v for k,v in expected.items())
            records[mode] = dict(answer_sha256=receipt["answer_sha256"],source_sha256=row["source"],
                                 complete_trace_matched=True,wall_seconds=elapsed)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("Pin one CPU")
    folder = Path("models/masked_count_definition")
    pin = lambda p:sha256(Path(p).read_bytes()).hexdigest()
    if pin(folder/"fit.json")!=args.fit_sha256:
        raise ValueError("Terminal fit digest differs")
    fit = json.loads((folder/"fit.json").read_bytes())
    if pin(folder/"counts.json.gz")!=fit["files"]["counts.json.gz"]:
        raise ValueError("Count state differs")
    runtime = pin(deployed.__file__)
    bank = pin(data.PUBLIC/"fit.jsonl.gz")
    if runtime not in fit["bindings"].values() or bank not in fit["bindings"].values():
        raise ValueError("Unbound FIT bank or implementation")
    start,cpu = perf_counter(),process_time()
    model = deployed.Model.load(folder)
    tables = Tables(json.loads(gzip.decompress((folder/"counts.json.gz").read_bytes())))
    atlas = ink.atlas("primary")
    codes = {ch:i for i,ch in enumerate(sorted(ink.ALPHABET[1:],key=lambda ch:atlas[ord(ch)-32].tobytes()))}
    counts,errors = Counter(),Counter()
    rows = list(islice(data.train(),16))
    source_hashes = [compare_page(model,tables,row,codes,counts,errors) for row in rows]
    del tables
    cli = fresh_cli(model,rows[0])
    assert len(set(source_hashes))==16
    group=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    report = dict(fit_sha256=args.fit_sha256, counts_sha256=fit["files"]["counts.json.gz"],runtime_sha256=runtime,
                  fit_bank_sha256=bank,audit_sha256=pin(__file__),sources=source_hashes,fixture=fixture(),fresh_cli=cli,
                  counts=dict(counts),max_abs_difference=dict(errors),seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                  memory_peak_bytes=int((group/"memory.peak").read_text()),swap_peak_bytes=int((group/"memory.swap.peak").read_text()))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
