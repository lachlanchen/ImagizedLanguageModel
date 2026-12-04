"""Independent conditional and sequence likelihood replay on the first 16 internal TRAIN sources."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cached_property
import gc
import gzip
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from ilm import definition_count as production
from ilm import derivative_ink as ink
from scripts.check_definition_count_paths import fixture
from scripts.etym import definition_count_data as data


EOS, BASE, HEAD, NEXT, BOS = -1, -2, -3, -4, -5
START = ((BOS, BOS),None)


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def ranks():
    atlas = ink.atlas("primary")
    rank_order = sorted(zip(ink.ALPHABET[1:],atlas[1:]),key=lambda x:x[1].tobytes())
    return {letter:i for i,(letter,_) in enumerate(rank_order)}


def encode(word, codes):
    return bytes(codes[c] for c in word)


class DenseCounts:
    """Construct each full action vector by normalized count interpolation in order."""
    def __init__(self, raw):
        self.words = [bytes.fromhex(w) for w in raw["words"]]
        self.vocab = {w:i for i,w in enumerate(self.words)}
        self.glyph = raw["glyph_counts"]
        self.tokens = raw["token_count"]
        self.end = Fraction(self.tokens+1,sum(self.glyph)+2)
        self.glyph_p = [Fraction(n+1,sum(self.glyph)+94) for n in self.glyph]
        root = next(c for a,h,c in raw["tables"] if not a and not h)
        self.actions = sorted(a for a,_ in root)
        self.where = {a:i for i,a in enumerate(self.actions)}
        self.rows = {}
        for a,h,c in raw["tables"]:
            ns = np.array([n for _,n in c],dtype=np.int64)
            ix = np.array([self.where[action] for action,_ in c],dtype=np.intp)
            self.rows[bytes.fromhex(a),tuple(h)] = (ix,ns,int(ns.sum()))
        self.root = np.zeros(len(root))
        idx,counts,total = self.rows[b"",()]
        self.root[idx] = counts/total

    def contexts(self, affix, hist):
        return ([(b"",hist[1:]),(b"",hist)],[(affix,()),(affix,hist[1:]),(affix,hist)])

    def amounts(self, affix, hist):
        current = self.root
        global_ctx,local_ctx = self.contexts(affix,hist)
        for keys in (global_ctx,local_ctx):
            for ctx in keys:
                if ctx in self.rows:
                    idx,ns,total = self.rows[ctx]
                    current = current*8
                    current[idx] += ns
                    current /= total+8
            if keys is global_ctx:
                global_p = current
        return (global_p+current)/2

    def exact_expectation(self, affix, hist, event):
        def numerator(table):
            ix,ns,total = table
            return int(ns[event[ix]].sum()),total
        n,d = numerator(self.rows[b"",()])
        current = Fraction(n,d)
        global_ctx,local_ctx = self.contexts(affix,hist)
        for keys in (global_ctx,local_ctx):
            for ctx in keys:
                if ctx in self.rows:
                    n,d = numerator(self.rows[ctx])
                    current = (n+8*current)/(d+8)
            if keys is global_ctx:
                broad = current
        return (broad+current)/2

    def open_log(self, word):
        return (math.log2(self.end)+(len(word)-1)*math.log2(1-self.end)
                + math.fsum(math.log2(self.glyph_p[c]) for c in word))

    @cached_property
    def eos_floor(self):
        # Every valid set contains EOS. Conditioning on it cannot lower an
        # unconditioned positive mass. Maxima by context order cover all histories.
        base_index, base_counts, base_total = self.rows[b"",()]
        root_counts = dict(zip(base_index.tolist(),base_counts.tolist()))
        p = Fraction(root_counts[self.where[EOS]],base_total)
        for k in (1,2):
            largest = max(n for (a,h),(_,_,n) in self.rows.items() if not a and len(h)==k)
            p *= Fraction(8,8+largest)
        return float(p*Fraction(63,128))


class Conditional:
    def __init__(self, counts, page, arm):
        self.counts = counts
        self.page = page
        self.gloss = tuple(sorted(page.gloss)) if arm=="bag" else () if arm=="plain" else page.gloss
        words = set(counts.words) | set(self.gloss) | {page.base,page.head} | {bytes([j]) for j in range(94)}
        # Position zero is EOS; subsequent surfaces are in actual byte-order tie order.
        self.words = [None,*sorted(words)]
        self.index = {w:i for i,w in enumerate(self.words)}
        self.log_open = np.array([-math.inf]+[counts.open_log(w)-6 for w in self.words[1:]])
        self.escape_mass = np.exp2(self.log_open)
        # Complement of the finite candidate set resolved by exact word length.
        included = defaultdict(list)
        for w,p in zip(self.words[1:],self.escape_mass[1:]):
            included[len(w)].append(p)
        L = max(included)
        end = float(counts.end)
        self.other_open = (1-end)**L/64 + math.fsum(
            end*(1-end)**(k-1)/64 - math.fsum(included[k]) for k in range(1,L+1))
        if self.other_open < 0:
            raise ValueError("Negative open tail")
        self.routes = {}
        self.floor = counts.eos_floor

    def address_map(self,pointer):
        if pointer not in self.routes:
            mapping = {EOS:0,BASE:self.index[self.page.base],HEAD:self.index[self.page.head]}
            for i,w in enumerate(self.gloss):
                mapping[-6-i] = self.index[w]
            if pointer is not None and pointer+1<len(self.gloss):
                mapping[NEXT] = self.index[self.gloss[pointer+1]]
            self.routes[pointer] = np.array([self.index[self.counts.words[a]] if a>=0 else mapping.get(a,-1)
                                              for a in self.counts.actions])
        return self.routes[pointer]

    def next(self,state,w):
        hist,ptr = state
        first = self.gloss.index(w) if w in self.gloss else None
        follows = ptr is not None and ptr+1<len(self.gloss) and self.gloss[ptr+1]==w
        role = self.counts.vocab.get(w,len(self.counts.vocab))
        if first is not None:
            role = -6-first
        if follows:
            role = NEXT
        if w==self.page.head:
            role = HEAD
        if w==self.page.base:
            role = BASE
        return (hist[1],role),ptr+1 if follows else first

    def masses(self,state,stats,peaks):
        hist,ptr = state
        action = self.counts.amounts(self.page.affix,hist)
        route = self.address_map(ptr)
        valid = route>=0
        normalizer = action[valid].sum()
        counted = np.bincount(route[valid],weights=action[valid],minlength=len(self.words))
        mass = counted*(63/(64*normalizer))+self.escape_mass
        peaks["action_sum_error"] = max(peaks["action_sum_error"],abs(float(action.sum())-1))
        peaks["whole_distribution_error"] = max(peaks["whole_distribution_error"],
                                                   abs(math.fsum(mass)+self.other_open-1))
        peaks["invalid_action_mass"] = max(peaks["invalid_action_mass"],1-float(normalizer))
        if mass[0] < self.floor-1e-15:
            raise ValueError("EOS below its guaranteed floor")
        top = int(mass.argmax())
        near = np.flatnonzero(mass[top]-mass<1e-13)
        if len(near)>1:
            # Compare exact rational weights if binary arithmetic could affect a winner.
            stats["near_tie_states"] += 1
            normal = self.counts.exact_expectation(self.page.affix,hist,valid)
            def exact(j):
                w = self.words[j]
                count = self.counts.exact_expectation(self.page.affix,hist,route==j)
                op = (self.counts.end*(1-self.counts.end)**(len(w)-1)*
                      math.prod(self.counts.glyph_p[c] for c in w)) if w else 0
                return (63*count/normal+op)/64
            scores = [exact(i) for i in near]
            top = int(near[scores.index(max(scores))])
            stats["exact_top_ties"] += int(scores.count(max(scores))>1)
        return mass, self.words[top], float(normalizer)

    def logp(self,mass,w):
        i = self.index.get(w)
        if i is None or mass[i]==0:
            return self.counts.open_log(w)-6
        return math.log2(mass[i])


def read_inputs():
    items = list(islice(data.train(),16))
    if len({r['id'] for r in items})!=16:
        raise ValueError("Expected 16 distinct TRAIN rows")
    # The first different family after the recipient is the identical exchange
    # rule on TRAIN. Consume further TRAIN rows only if the first 16 do not suffice.
    for i,row in enumerate(items):
        donor = next((r for r in items[i+1:] if r["group"]!=row["group"]),None)
        if donor is None:
            for r in islice(data.train(),i+1,None):
                if r["group"]!=row["group"]:
                    donor = r
                    break
        if donor is None:
            donor = next((r for r in items if r["group"]!=row["group"]),None)
        if donor is None:
            raise ValueError("No different TRAIN family")
        yield row,donor


def audit_page(row,donor,arm,counts,model,codes,stats,peaks):
    source = ink.source(*(row[k] for k in ink.FIELDS))
    if sha256(source).hexdigest()!=row["source"]:
        raise ValueError("TRAIN crop changed")
    if arm=="exchanged":
        original_donor = ink.source(*(donor[k] for k in ink.FIELDS))
        if sha256(original_donor).hexdigest()!=donor["source"]:
            raise ValueError("TRAIN donor crop changed")
        source = ink.source(row["head"],row["base"],row["affix"],donor["base_gloss"])
    page = production.Page.read(source)
    mode = "ordered" if arm=="exchanged" else arm
    roles = production.Roles(page,mode)
    law = Conditional(counts,page,mode)
    stats["sources"] += 1
    seen = {}
    deployed_open = np.array([0.]+[2**(model.open_log(w)-6) for w in law.words[1:]])
    peaks["open_surface_difference"] = max(peaks["open_surface_difference"],
                                            float(np.abs(deployed_open-law.escape_mass).max()))

    def conditional(state):
        if state in seen:
            return seen[state]
        mass,winner,valid = law.masses(state,stats,peaks)
        pro_winner = model.choose(roles,state)
        if pro_winner!=winner:
            stats["mode_discrepancies"] += 1
        parts,scale = model.distribution(roles,state)
        peaks["valid_normalizer_difference"] = max(peaks["valid_normalizer_difference"],abs(valid-63/(64*scale)))
        # Gather the production mixture on its own addresses and compare every
        # supported source/literal surface. Only the open component lies outside.
        sums = defaultdict(float)
        hist,ptr = state
        for table,coef in parts:
            for a,n in table.counts.items():
                if a>=0:
                    w = counts.words[a]
                elif a==EOS:
                    w = None
                elif a==BASE:
                    w = roles.base
                elif a==HEAD:
                    w = roles.head
                elif a==NEXT:
                    k = roles.following(ptr)
                    if k is None:
                        continue
                    w = roles.gloss[k]
                elif 0<=-6-a<len(roles.gloss):
                    w = roles.gloss[-6-a]
                else:
                    continue
                sums[w] += coef*n
        observed = deployed_open.copy()
        for w,n in sums.items():
            observed[law.index[w]] += scale*n
        peaks["full_surface_mass_difference"] = max(peaks["full_surface_mass_difference"],
                                                       float(np.abs(observed-mass).max()))
        if state == START:
            for w in law.words:
                error = abs(law.logp(mass,w)-model.score_word(roles,state,w))
                peaks["first_step_direct_log2_difference"] = max(peaks["first_step_direct_log2_difference"],error)
            stats["direct_first_step_checks"] += len(law.words)
        stats["surface_entries"] += len(mass)
        stats["states"] += 1
        seen[state] = mass,winner
        return mass,winner

    def update(state,w):
        independent = law.next(state,w)
        if independent!=roles.advance(state,w,model.vocabulary):
            raise ValueError("Incorrect visible feedback")
        return independent

    for ref in row["definitions"]:
        target = ink.answer(ref)
        words = tuple(encode(w,codes) for w in ink.read_answer(target).split())
        assert production.target_words(target)==words
        state,terms = START,[]
        for w in (*words,None):
            mass,_ = conditional(state)
            logp = law.logp(mass,w)
            diff = abs(logp-model.score_word(roles,state,w))
            peaks["conditional_bits_difference"] = max(peaks["conditional_bits_difference"],diff)
            terms.append(-logp)
            if w is not None:
                state = update(state,w)
            stats["scored_decisions"] += 1
        started = perf_counter()
        production_bits = model.score(page,words)
        stats["public_sequence_score_seconds"] += perf_counter()-started
        diff = abs(math.fsum(terms)-production_bits)
        peaks["sequence_bits_difference"] = max(peaks["sequence_bits_difference"],diff)
        stats["senses"] += 1
    state,words,stop = START,[],"cap"
    for _ in range(48):
        _,w = conditional(state)
        if w is None:
            stop = "eos" if words else "empty"
            break
        words.append(w)
        state = update(state,w)
    started = perf_counter()
    observed = model.predict(source)
    stats["public_predict_seconds"] += perf_counter()-started
    emitted = tuple(encode(w,codes) for w in ink.read_answer(observed["png"]).split())
    stats["matched_free_records"] += int(observed["stop"]==stop and emitted==tuple(words)
                                          and observed["length"]==len(words))
    stats["stop_"+stop] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--fit-sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0))!=1:
        parser.error("Pin CPU")
    manifest = args.model/"fit.json"
    if sha(manifest)!=args.fit_sha256:
        raise ValueError("Unverified terminal model")
    receipt = json.loads(manifest.read_bytes())
    rows = list(read_inputs())
    codes = ranks()
    by_mode = {}
    for mode in ("ordered","plain","bag"):
        name = mode+".json.gz"
        raw = (args.model/name).read_bytes()
        if sha256(raw).hexdigest()!=receipt["files"][name]:
            raise ValueError("Count table changed")
        counts = DenseCounts(json.loads(gzip.decompress(raw)))
        model = production.Model.load(args.model,mode)
        for arm in (("ordered","exchanged") if mode=="ordered" else (mode,)):
            stats,peaks = Counter(),Counter()
            start,cpu = perf_counter(),process_time()
            for row,donor in rows:
                audit_page(row,donor,arm,counts,model,codes,stats,peaks)
            by_mode[arm] = dict(counts=dict(stats),maxima=dict(peaks),eos_probability_floor=counts.eos_floor,
                                elapsed_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
        del model,counts,raw
        gc.collect()
    cgroup = Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    result = dict(fixture=fixture(),fit_sha256=args.fit_sha256,assets=receipt["files"],
                  peak_memory_bytes=int((cgroup/"memory.peak").read_text()),
                  peak_swap_bytes=int((cgroup/"memory.swap.peak").read_text()),cpu_affinity=sorted(os.sched_getaffinity(0)),
                  source_sha256=[r["source"] for r,_ in rows],train_bank_sha256=sha(data.PUBLIC/"train.jsonl.gz"),
                  runtime_sha256=sha(production.__file__),audit_sha256=sha(__file__),by_arm=by_mode)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for arm,x in by_mode.items():
        if (x["maxima"]["first_step_direct_log2_difference"]>1e-8 or x["counts"]["matched_free_records"]!=16 or x["counts"].get("mode_discrepancies",0)>0 or
            max(x["maxima"][k] for k in ("whole_distribution_error","full_surface_mass_difference"))>1e-10 or
            x["maxima"]["sequence_bits_difference"]>1e-8):
            raise ValueError(f"Recorded discrepancy in {arm}")


if __name__=="__main__":
    main()
