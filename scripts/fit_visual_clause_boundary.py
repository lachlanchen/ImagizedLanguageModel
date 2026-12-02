"""Prepare the registered optical cohort on CPU; train or resume its eight-epoch GPU fit."""

import argparse
from contextlib import contextmanager, ExitStack
import os
import sys

if __name__=="__main__":
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="2"
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    if sys.argv[1:]==["prepare"]:
        os.environ["CUDA_VISIBLE_DEVICES"]=""

from collections import Counter
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import socket
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
from safetensors.torch import save_file, load_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.clause_boundary import (
    CONFIG, PARENT_SHA, BoundaryNetwork, ClauseBoundaryWriter, descriptor, position_bin,
)
from ilm.visual_lm.natural_reason import picture
from scripts.fit_visual_clause_split import alignment, digest, family
from scripts.natural_reason_data import ROOT, word

NAME="visual_clause_boundary"
WORK=ROOT/"artifacts"/NAME/"training"
MODEL=ROOT/"models"/NAME
FIT=ROOT/"references/evidence"/NAME/"fit.json"
PREP=WORK/"prepare.json"
TRAIN=ROOT/"data/wiki_split_source/train.tsv.zip"
PARENT=ROOT/"artifacts/visual_clause_split/training"
PARENT_FIT=ROOT/"references/evidence/visual_clause_split/fit.json"
BANK=ROOT/"models/visual_clause_split/operations.zip"
PROTOCOL=ROOT/"references/visual_clause_boundary_protocol.md"
E66=ROOT/"artifacts/e66_workstation"
REPLAY=ROOT/"references/evidence/e66_frozen_join.json"


@contextmanager
def lock(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def atomic(path,write):
    """Commit a single complete file, including after a worker interruption."""
    with NamedTemporaryFile(dir=path.parent,prefix="."+path.name+"-",delete=False) as f:
        temp=Path(f.name)
    try:
        write(temp)
        with temp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(temp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def store(path,obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2)+"\n"))


def load(path):
    return json.loads(path.read_bytes())


def checked(path,expected):
    if digest(path)!=expected:
        raise ValueError(f"Digest mismatch: {path.name}")


def schedule(lengths,epoch):
    perm=np.random.default_rng(CONFIG["seed"]+epoch).permutation(len(lengths))
    # Local stable length sorting reduces convolutional padding while reshuffling every epoch.
    chunks=np.split(perm,np.arange(CONFIG["sort_window"],len(perm),CONFIG["sort_window"]))
    return np.concatenate([block[np.argsort(lengths[block],kind="stable")] for block in chunks])


def order_hash(order):
    return sha256(order.astype("<i8",copy=False).tobytes()).hexdigest()


def replay_cpu(model_dir,samples):
    writers={a:ClauseBoundaryWriter(model_dir,a) for a in ("literal","position")}
    counts=Counter()
    for _,ink,_ in samples:
        buff=BytesIO()
        picture(ink).save(buff,format="PNG")
        with Image.open(BytesIO(buff.getvalue())) as image:
            baseline,original=writers["literal"].literal.answer(image)
            proposals=writers["literal"].proposals(image)
            groups,meta=writers["literal"].answer(image)
            assert groups==baseline and meta["split"]==original["split"]
            if proposals:
                assert proposals[0]["literal_best"] and proposals[0]["literal_decision"]==original
                assert len({r["splice"] for r in proposals})==len(proposals)
                winner=max(proposals,key=lambda r:r["position_score"])
                assert writers["position"].answer(image)[0]==winner["groups"]
                for r in proposals:
                    got,at=writers["literal"].answer_at(image,r["splice"])
                    assert got==r["groups"] and at["operation"]==r["literal_decision"]["operation"]
            assert not writers["literal"].answer_at(image,-1)[1]["split"]
            counts["training_pngs"]+=1
            counts["available_sites"]+=len(proposals)
            counts["multiple_site_pages"]+=len(proposals)>1
    return dict(counts)


def prepare(tmp):
    start=time.monotonic()
    parent=load(PARENT_FIT)
    checked(PARENT_FIT,"01786c99b4b76b4547aacf9e19335470fedf26b23687f55a4aba4a64f0321ed2")
    checked(PROTOCOL,"3e1af34eadc3d78e5efe635cc081cc3b2e9461815049765d2fda73459bfa631a")
    checked(TRAIN,parent["upstream_sha256"]["train.tsv.zip"])
    checked(BANK,PARENT_SHA)
    for name in ("rows.jsonl.gz","word_hashes.jsonl.gz"):
        checked(PARENT/name,parent["private_training_files"][name])
    with gzip.open(PARENT/"word_hashes.jsonl.gz","rt") as f:
        ids={bytes.fromhex(s.strip()):i for i,s in enumerate(f,1)}
    src_cache,cache_index={},{}
    features=[np.zeros(CONFIG["feature_size"],dtype=np.uint8)]
    def encode(token):
        if token not in src_cache:
            src_cache[token]=ids[sha256(word(token)).digest()]
        return src_cache[token]

    cap=parent["training"]["outcomes"]["eligible"]
    source=np.zeros((cap,CONFIG["max_source"]),dtype=np.int32)
    lengths=np.zeros(cap,dtype=np.int16)
    labels=np.zeros(cap,dtype=np.int16)
    ranks=np.zeros(cap,dtype=np.int32)
    bins=np.zeros(CONFIG["bins"],dtype=np.int64)
    statuses=Counter()
    ordered=sha256()
    samples=[]
    n=cursor=0
    with gzip.open(PARENT/"rows.jsonl.gz","rt") as ledger,ZipFile(TRAIN) as archive,archive.open("train.tsv") as raw:
        for rank,rec in enumerate(map(json.loads,ledger),1):
            while cursor<rec["release_row"]:
                line=next(raw)
                cursor+=1
            row=line.rstrip(b"\r\n")
            rowhash=sha256(row).digest()
            s,t=row.split(b"\t",1)
            assert rowhash.hex()==rec["row_sha256"] and rec["rank"]==rank and family(s.decode()).hex()==rec["family"]
            ordered.update(rowhash)
            statuses[rec["status"]]+=1
            if rec["status"]!="eligible":
                continue
            forms=s.decode().split()
            src=[encode(w) for w in forms]
            ys=[[encode(w) for w in sentence.split()] for sentence in t.decode().split("<::::>")]
            why,cut=alignment(src,ys[0]+[0]+ys[1])
            assert why=="eligible" and cut is not None
            site,end,mid=cut
            assert (site,end-site,mid)==(rec["splice"],rec["consumed"],rec["literal"])
            assert CONFIG["min_source"]<=len(src)<=CONFIG["max_source"] and 3<=site<=len(src)-3
            for j,(idx,form) in enumerate(zip(src,forms,strict=True)):
                if idx not in cache_index:
                    cache_index[idx]=len(features)
                    features.append(descriptor(word(form)))
                source[n,j]=cache_index[idx]
            lengths[n],labels[n],ranks[n]=len(src),site,rank
            bins[position_bin(site,len(src))]+=1
            if len(samples)<64:
                samples.append((rank,[word(w) for w in forms],site))
            n+=1
            if n%10000==0:
                print(f"Prepared {n:,} eligible pictured sentences",flush=True)
    assert rank==100000 and n==cap==51273 and ordered.hexdigest()==parent["training"]["ordered_row_digest"]
    assert statuses==parent["training"]["outcomes"] and bins.sum()==n
    features=np.stack(features)
    # Shape IDs index immutable pixel descriptors only; the deployed network accepts descriptors directly.
    np.savez_compressed(tmp/"dataset.npz",source=source[:,:int(lengths.max())],lengths=lengths,
                        labels=labels,training_ranks=ranks,features=features)
    private_hash=digest(tmp/"dataset.npz")
    prior=((bins+1)/(n+len(bins))).tolist()
    store(tmp/"config.json",dict(config=CONFIG,position_counts=bins.tolist(),position_prior=prior,
                                 literal_bank=PARENT_SHA,dataset=private_hash))
    os.link(BANK,tmp/"operations.zip")
    checks=replay_cpu(tmp,samples)
    assert checks["multiple_site_pages"]>0
    torch.manual_seed(CONFIG["seed"])
    net=BoundaryNetwork()
    x=torch.from_numpy(features[source[:8,:int(lengths[:8].max())]])
    lens=torch.from_numpy(lengths[:8].astype(np.int64))
    targets=torch.from_numpy(labels[:8].astype(np.int64))
    logits=net(x,lens)
    loss=F.cross_entropy(logits,targets)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with torch.no_grad():
        n0=int(lens[0])
        assert torch.allclose(logits[0,3:n0-2],net(x[:1,:n0],lens[:1])[0,3:n0-2],atol=2e-5,rtol=1e-5)
    # Test the actual model/optimizer checkpoint format before any optimizer step.
    opt=make_optimizer(net)
    atomic(tmp/"storage_probe.pt",lambda p:torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict()),p))
    verify=torch.load(tmp/"storage_probe.pt",map_location="cpu",weights_only=True)
    other=BoundaryNetwork()
    other.load_state_dict(verify["net"])
    make_optimizer(other).load_state_dict(verify["optimizer"])
    assert all(torch.equal(p,q) for p,q in zip(net.parameters(),other.parameters(),strict=True))
    orders={}
    for epoch in range(1,CONFIG["epochs"]+1):
        indices=schedule(lengths,epoch)
        assert np.array_equal(np.sort(indices),np.arange(n))
        orders[str(epoch)]=order_hash(indices)
    assert len(set(orders.values()))==CONFIG["epochs"]
    paths=[Path(__file__).resolve(),ROOT/"ilm/visual_lm/clause_boundary.py",ROOT/"ilm/visual_lm/clause_split.py",
           ROOT/"ilm/visual_lm/natural_reason.py",ROOT/"ilm/visual_lm/optical_rewrite.py",
           ROOT/"scripts/fit_visual_clause_split.py",ROOT/"scripts/natural_reason_data.py",
           ROOT/"scripts/etym/dictionary_parts.py",ROOT/"scripts/etym/dictionary_stream.py",
           PROTOCOL,PARENT_FIT,BANK,TRAIN,PARENT/"rows.jsonl.gz",PARENT/"word_hashes.jsonl.gz"]
    receipt=dict(phase="prepared",config=CONFIG,selected_rows=rank,supervised=n,outcomes=statuses,
                 ordered_training_rows=ordered.hexdigest(),features=len(features)-1,
                 input_shape=list(x.shape),source_length_range=[int(lengths.min()),int(lengths.max())],
                 target="Length of shared optical prefix. Softmax over sites 3 through source length minus 3 inclusive.",
                 position_prior="20 normalized floor(20*splice/n) bins, one added count per bin; ties use literal rank.",
                 descriptors="Rounded 8x8 mean-ink grids of full horizontal run, first glyph and last glyph; width in glyph cells capped at 255.",
                 samples=checks,cpu_backward_loss=float(loss.detach()),optimizer_steps=0,
                 parameters=sum(p.numel() for p in net.parameters()),dataset=private_hash,
                 model_config=digest(tmp/"config.json"),epoch_orders=orders,
                 bindings={str(p.relative_to(ROOT)):digest(p) for p in paths},seconds=time.monotonic()-start)
    for name,dest in (("dataset.npz",WORK),("config.json",MODEL),("operations.zip",MODEL)):
        (tmp/name).replace(dest/name)
    store(PREP,receipt)
    print(json.dumps({k:receipt[k] for k in ("supervised","features","samples","parameters","seconds")}),flush=True)


def check_prepared():
    rec=load(PREP)
    if rec["config"]!=CONFIG or rec["supervised"]!=51273:
        raise ValueError("Training configuration or cohort mismatch")
    checked(WORK/"dataset.npz",rec["dataset"])
    checked(MODEL/"config.json",rec["model_config"])
    checked(MODEL/"operations.zip",PARENT_SHA)
    for path,h in rec["bindings"].items():
        checked(ROOT/path,h)
    return rec


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=CONFIG["learning_rate"],weight_decay=CONFIG["weight_decay"],
                             betas=(0.9,0.999),eps=1e-8,foreach=False,fused=False)


def replay_receipt():
    if not all((E66/arm/"complete").is_file() for arm in ("plain","mixer")) or not REPLAY.is_file():
        raise RuntimeError("E66 and its endpoint replay must complete before the boundary GPU fit")
    receipt=load(REPLAY)
    checked(ROOT/"references/e66_frozen_join_protocol.md",receipt["protocol"])
    if set(receipt["arms"])!={"plain","mixer"} or receipt["paired_targets"]<=0:
        raise ValueError("Incomplete E66 endpoint replay receipt")
    return digest(REPLAY)


def hardware():
    if not torch.cuda.is_available() or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The boundary fit requires one visible RTX 4090 at device 0")
    p=torch.cuda.get_device_properties(0)
    return dict(device=p.name,device_uuid=str(p.uuid),vram=p.total_memory,torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),host=socket.gethostname(),
                python=platform.python_version())


def train(rec,replay):
    hw=hardware()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    device=torch.device("cuda:0")
    net=BoundaryNetwork().to(device)
    opt=make_optimizer(net)
    prep_hash=digest(PREP)
    start_file=WORK/"started.json"
    if not start_file.exists():
        store(start_file,dict(started_unix=time.time(),hardware=hw,preparation=prep_hash,replay=replay))
    first=load(start_file)
    if (first["hardware"],first["preparation"],first["replay"])!=(hw,prep_hash,replay):
        raise ValueError("Resume environment differs from the first training attempt")
    with np.load(WORK/"dataset.npz",allow_pickle=False) as data:
        lengths=data["lengths"].astype(np.int64)
        lens=torch.from_numpy(lengths).to(device)
        src=torch.from_numpy(data["source"]).to(device)
        bank=torch.from_numpy(data["features"]).to(device)
        gold=torch.from_numpy(data["labels"].astype(np.int64)).to(device)
    checkpoints=WORK/"epochs"
    checkpoints.mkdir(exist_ok=True)
    paths=sorted(checkpoints.glob("epoch-*.pt"))
    if [p.name for p in paths]!=[f"epoch-{e:02d}.pt" for e in range(1,len(paths)+1)] or len(paths)>8:
        raise ValueError("Epoch checkpoint sequence is incomplete")
    history=[]
    if paths:
        state=torch.load(paths[-1],map_location="cpu",weights_only=True)
        if state["preparation"]!=prep_hash or state["epoch"]!=len(paths) or state["hardware"]!=hw:
            raise ValueError("Checkpoint does not belong to this fit")
        net.load_state_dict(state["net"],strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"],device=device)
        history=state["history"]
        assert len(history)==len(paths)
        del state
    n=len(lengths)
    for epoch in range(len(paths)+1,CONFIG["epochs"]+1):
        begin=time.monotonic()
        order=schedule(lengths,epoch)
        h=order_hash(order)
        assert h==rec["epoch_orders"][str(epoch)]
        net.train()
        total=torch.zeros((),dtype=torch.float64,device=device)
        hits=torch.zeros((),dtype=torch.int64,device=device)
        steps=0
        for j in range(0,n,CONFIG["batch"]):
            batch=order[j:j+CONFIG["batch"]]
            idx=torch.from_numpy(batch).to(device)
            width=int(lengths[batch].max())
            feats=bank[src[idx,:width].long()]
            targets=gold[idx]
            opt.zero_grad(set_to_none=True)
            logits=net(feats,lens[idx])
            loss=F.cross_entropy(logits,targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG["grad_clip"],error_if_nonfinite=True)
            opt.step()
            total+=loss.detach().double()*len(batch)
            hits+=(logits.detach().argmax(dim=1)==targets).sum()
            steps+=1
        torch.cuda.synchronize()
        record=dict(epoch=epoch,rows=n,steps=steps,order=h,mean_online_nll=float(total)/n,
                    online_exact_sites=int(hits),seconds=time.monotonic()-begin,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
        history.append(record)
        path=checkpoints/f"epoch-{epoch:02d}.pt"
        state=dict(epoch=epoch,preparation=prep_hash,hardware=hw,net=net.state_dict(),optimizer=opt.state_dict(),
                   history=history,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device))
        atomic(path,lambda p:torch.save(state,p))
        del state
        print(json.dumps(record),flush=True)
    assert len(history)==8 and sum(r["rows"] for r in history)==8*n
    final={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    weights=MODEL/"boundary.safetensors"
    atomic(weights,lambda p:save_file(final,str(p)))
    saved=load_file(str(weights),device="cpu")
    assert saved.keys()==final.keys() and all(torch.equal(final[k],saved[k]) for k in final)
    # Restore through the normal inference class and compare against the fitted endpoint on training ink.
    writer=ClauseBoundaryWriter(MODEL,"learned")
    net.eval()
    with torch.inference_mode():
        probe=bank[src[:8].long()]
        cpu_scores=writer.net(probe.cpu(),lens[:8].cpu())
        gpu_scores=net(probe,lens[:8]).cpu()
        mask=torch.isfinite(cpu_scores)
        assert torch.equal(mask,torch.isfinite(gpu_scores))
        drift=float((cpu_scores[mask]-gpu_scores[mask]).abs().max())
        torch.testing.assert_close(cpu_scores[mask],gpu_scores[mask],rtol=1e-4,atol=1e-4)
    finish=time.time()
    train_files={p.name:digest(p) for p in sorted(checkpoints.glob("epoch-*.pt"))}
    store(FIT,dict(status="complete",config=CONFIG,preparation=prep_hash,bindings=rec["bindings"],
                   replay=replay,selected_rows=rec["selected_rows"],supervised=n,epochs=history,
                   total_examples=n*8,total_steps=sum(r["steps"] for r in history),parameters=rec["parameters"],
                   weights=digest(weights),model_config=rec["model_config"],literal_bank=PARENT_SHA,hardware=hw,
                   training_started_unix=first["started_unix"],finished_unix=finish,
                   training_wall_seconds_including_interruptions=finish-first["started_unix"],
                   completed_epoch_seconds=sum(r["seconds"] for r in history),preparation_seconds=rec["seconds"],
                   completed_end_to_end_seconds=rec["seconds"]+finish-first["started_unix"],
                   checkpoints=train_files,cpu_gpu_training_probe_max_abs=drift))
    print(f"Frozen eighth epoch: {weights}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("prepare","train"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for path in (MODEL,WORK,FIT.parent):
        path.mkdir(parents=True,exist_ok=True)
    with lock(WORK):
        if args.task=="prepare":
            if PREP.exists():
                check_prepared()
                print("Verified existing preparation")
            else:
                with TemporaryDirectory(dir=WORK) as temp:
                    prepare(Path(temp))
            return
        if FIT.exists():
            checked(MODEL/"boundary.safetensors",load(FIT)["weights"])
            print("Final trained weights already verified")
            return
        replay=replay_receipt()
        rec=check_prepared()
        with ExitStack() as stack:
            for path in (ROOT/"artifacts/ilm_gpu0.lock",E66/"owner.lock"):
                stack.enter_context(lock(path))
            train(rec,replay)


if __name__=="__main__":
    main()
