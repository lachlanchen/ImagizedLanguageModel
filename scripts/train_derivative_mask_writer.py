"""Train one registered conditional denoiser using only family-held training images."""
import argparse
from collections import Counter
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import (MAX_SOURCE, MAX_TARGET, Network, Writer,
                                        source_addresses, source_words)
from scripts.observe_derivative_board_energy import difference, snapshot


ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"models/derivative_mask_writer"
PRIVATE=ROOT/"artifacts/derivative_mask_writer"
SEED=20261206


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verified(path,pin):
    if digest(path)!=pin: raise ValueError("Changed release "+str(path))


def prepare(rows):
    seen_src=set()
    seen_out=set()
    cases=[]
    counts=Counter()
    first=None
    for row in rows:
        page=ink.source(*(row[k] for k in ink.FIELDS))
        if first is None: first=page
        terms,fields=source_words(page)
        if terms!=(" ".join(row[k] for k in ink.FIELDS)).split()[:MAX_SOURCE]:
            raise ValueError("FIT optical input differs from source")
        counts["supplied_rows"]+=1
        targets=[]
        for text in row["definitions"]:
            surface=ink.read_answer(ink.answer(text))
            if surface!=ink.normalized(text): raise ValueError("FIT output differs from native words")
            words=surface.split()
            counts["all_alternatives"]+=1
            if not 0<len(words)<MAX_TARGET:
                counts["length_excluded"]+=1
                continue
            targets.append(words)
            seen_out.update(words)
        if targets:
            cases.append((row["id"],terms,fields,targets))
            seen_src.update(terms)
        else:
            counts["entire_row_excluded"]+=1
    generated=sorted(seen_out)
    vocab=generated+sorted(seen_src-seen_out)
    lex={word:i+2 for i,word in enumerate(vocab)}
    out={word:i+1 for i,word in enumerate(generated)}
    features=np.zeros((len(vocab)+2,ink.FEATURES),dtype=np.float32)
    for word,i in lex.items(): features[i]=ink.spelling(word)
    n=len(cases)
    arrays={k:np.zeros((n,MAX_SOURCE),dtype=np.int64) for k in ("lex","address","field")}
    x_lengths=[]
    targets=[]
    offsets=[]
    sense_counts=[]
    lengths=[]
    ids=[]
    for i,(key,terms,fields,senses) in enumerate(cases):
        ids.append(key)
        li,ai,_=source_addresses(terms,lex,out)
        m=len(terms)
        arrays["lex"][i,:m]=li
        arrays["field"][i,:m]=fields
        arrays["address"][i,:m]=ai
        x_lengths.append(m)
        offsets.append(len(targets))
        sense_counts.append(len(senses))
        for words in senses:
            y=np.zeros(MAX_TARGET,dtype=np.int64)
            y[:len(words)]=[out[w] for w in words]
            targets.append(y)
            lengths.append(len(words)+1)
    arrays["target"]=np.stack(targets)
    return (vocab,generated,features,arrays,np.array(x_lengths),np.array(lengths),np.array(offsets),
            np.array(sense_counts),ids,dict(counts),first)


def run(args):
    from scripts.etym import affix_definition_data as data
    pins={Path(p).resolve():h for p,h in args.pin}
    for path,expected in pins.items(): verified(path,expected)
    required=["references/evidence/affix_definition_data/preparation.json","references/evidence/visual_derivative_assessment/reservation.json",
              "references/evidence/visual_derivative_qwen/requests.json"]
    if any(ROOT/p not in pins for p in required): raise ValueError("Missing prospective source or panel seal")
    if MODEL.exists(): raise FileExistsError(MODEL)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng=np.random.default_rng(SEED)
    start=time.perf_counter()
    board_start = snapshot()
    table=prepare(data.train())
    vocab,generated,features,arrays,xlen,ylen,offsets,sense_counts,ids,counts,first=table
    tensors={k:torch.as_tensor(v,device="cuda") for k,v in arrays.items()}
    net=Network(features,len(generated)+1).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    pos=torch.arange(MAX_SOURCE,device="cuda")
    ledger=[]
    PRIVATE.mkdir(exist_ok=True,parents=True)
    ck=PRIVATE/"checkpoint.pt"
    binding={str(p.relative_to(ROOT)):h for p,h in pins.items()}
    for p in [Path(__file__).resolve(),ROOT/"ilm/derivative_mask_writer.py",ROOT/"ilm/derivative_ink.py",
              ROOT/"references/derivative_mask_writer_protocol.md",ROOT/"scripts/write_masked_definition.py",
              Path(data.__file__).resolve(),ROOT/"references/evidence/affix_definition_data/fit.jsonl.gz",
              ROOT/"references/evidence/derivative_mask_projection/result.json",
              ROOT/"scripts/observe_derivative_board_energy.py", ROOT/"scripts/measure_writer_energy.py",
              ROOT/"scripts/with_ilm_gpu"]:
        binding[str(p.relative_to(ROOT))]=digest(p)
    if ck.exists():
        if not args.resume: raise FileExistsError("Checkpoint exists; explicitly resume verified sweep")
        prev=torch.load(ck,map_location="cpu",weights_only=False)
        if prev["binding"]!=binding: raise ValueError("Checkpoint bindings changed")
        net.load_state_dict(prev["net"])
        opt.load_state_dict(prev["optimizer"])
        rng.bit_generator.state=prev["rng"]
        torch.set_rng_state(prev["cpu_rng"]);torch.cuda.set_rng_state(prev["cuda_rng"])
        ledger=prev["ledger"]
    first_sweep = len(ledger)
    for sweep in range(len(ledger),40):
        order=rng.permutation(len(ids))
        selected=offsets+sweep%sense_counts
        address_sha=sha256(np.column_stack((order,selected[order])).astype("<i8").tobytes()).hexdigest()
        losses=torch.zeros(3,device="cuda",dtype=torch.float64)
        dense_slots = 0
        sweep_start=time.perf_counter()
        for lo in range(0,len(order),64):
            rows=order[lo:lo+64]
            pick=selected[rows]
            m,n=int(xlen[rows].max()),int(ylen[pick].max())
            ix=torch.as_tensor(rows,device="cuda")
            iy=torch.as_tensor(pick,device="cuda")
            t=tensors["target"][iy,:n]
            lengths=torch.as_tensor(ylen[pick],device="cuda")
            sp=pos[:m][None,:]>=torch.as_tensor(xlen[rows],device="cuda")[:,None]
            tp=pos[:n][None,:]>=lengths[:,None]
            state,ls=net.encode(tensors["lex"][ix,:m],tensors["field"][ix,:m],sp)
            rate=.15+.85*torch.rand((len(rows),1),device="cuda")
            full=torch.rand((len(rows),1),device="cuda")<.25
            mask=((torch.rand(t.shape,device="cuda")<rate)|full)&~tp
            mask[:,0]|=~mask.any(1)
            probs=net.supervised_mass(state,sp,net.embed(t+1),mask,tp,tensors["address"][ix,:m],t)
            term=-probs.clamp_min(1e-30).log().sum()
            dense_slots += t.numel()
            loss=term/mask.sum()+.3*F.cross_entropy(ls,lengths-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
            losses+=torch.stack((term.detach(),mask.sum(),loss.detach()*len(rows)))
        nll,slots,total=losses.cpu().tolist()
        if not np.isfinite(total): raise ValueError("Nonfinite training loss")
        ledger.append(dict(sweep=sweep+1,presentations=len(ids),updates=(len(ids)+63)//64,masked=int(slots),
                           padded_target_slots=dense_slots, vocabulary_logits=int(slots)*(len(generated)+1),
                           word_nll=nll/slots,objective=total/len(ids),schedule_sha256=address_sha,
                           optimization_seconds=time.perf_counter()-sweep_start))
        print(json.dumps(ledger[-1]),flush=True)
        tmp=ck.with_suffix(".part")
        torch.save(dict(binding=binding,net=net.state_dict(),optimizer=opt.state_dict(),ledger=ledger,
                        rng=rng.bit_generator.state,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
        tmp.replace(ck)
    stage=PRIVATE/"release"
    stage.mkdir(exist_ok=True)
    save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},str(stage/"writer.safetensors"))
    np.save(stage/"optics.npy",features,allow_pickle=False)
    (stage/"words.json.gz").write_bytes(gzip.compress(json.dumps(dict(lexical=vocab,output_count=len(generated))).encode(),mtime=0))
    license_bytes = verified_license(data)
    (stage/"WORDNET-LICENSE.txt").write_bytes(license_bytes)
    board_end = snapshot()
    board_energy = dict(
        start=board_start, end=board_end, **difference(board_start, board_end),
        first_sweep=first_sweep, completed_sweeps=len(ledger)-first_sweep,
        scope="Physical GPU0 during this service's training preparation, optimization and asset writing",
    )
    receipt=dict(bindings=binding,files={name:digest(stage/name) for name in ("writer.safetensors","optics.npy","words.json.gz","WORDNET-LICENSE.txt")},
                 sources="English Wiktionary contributors via Kaikki/Wiktextract (CC BY-SA 4.0), Princeton WordNet 3.0",
                 counts=counts,train_rows=len(ids),eligible_definitions=len(ylen),source_and_target_forms=len(vocab),
                 generated_forms=len(generated),parameters=sum(p.numel() for p in net.parameters()),sweeps=ledger,
                 board_energy=board_energy,
                 train_seconds=sum(row["optimization_seconds"] for row in ledger),session_seconds=time.perf_counter()-start,
                 gpu_peak=torch.cuda.max_memory_allocated(),checkpoint_sha256=digest(ck))
    (stage/"fit.json").write_text(json.dumps(receipt,indent=2)+"\n")
    torch.set_num_threads(1)
    rt=Writer.load(stage)
    sample=rt.predict(first)
    if ink.read_answer(sample["png"])!=sample["text"]: raise ValueError("Release replay failed")
    stage.rename(MODEL)
    print(digest(MODEL/"fit.json"),flush=True)


def verified_license(data):
    name = "WORDNET-LICENSE.txt"
    path = data.RECEIPT.parent/name
    verified(path, data.manifest()["files"][name])
    return path.read_bytes()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pin",action="append",nargs=2,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0": raise RuntimeError("Select physical GPU0")
    with (ROOT/"artifacts/ilm_gpu0.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        priority=ROOT/"artifacts/e66b_like_text/visual_priority.json"
        with priority.open("x") as claim:
            claim.write(json.dumps(dict(reason="Pictured derivative definitions",pid=os.getpid())))
            claim.flush()
            try: run(args)
            finally:
                if priority.exists() and priority.stat().st_ino==os.fstat(claim.fileno()).st_ino:
                    priority.unlink()
