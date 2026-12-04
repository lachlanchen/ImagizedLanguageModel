"""Compare dense and exact sparse PNG-to-PNG greedy decoding on fixed internal TRAIN inputs."""
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import statistics
from time import perf_counter, process_time

from ilm import definition_count as dense
from ilm import definition_count_sparse as sparse
from ilm import derivative_ink as ink
from scripts.audit_definition_count_likelihood import read_inputs

MODEL = Path("models/definition_count_writer")
FIT = "e60b0ef915067f88914d6967d842f886116324cb5d815074616cede5e553650d"
PRIOR = Path("references/evidence/definition_count_likelihood/train_replay.json")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("Process RSS unavailable")


def make_cases():
    cases = {"original":[], "exchanged":[]}
    hashes = []
    for row,donor in read_inputs():
        png = ink.source(*(row[k] for k in ink.FIELDS))
        hashes.append(digest(png))
        if hashes[-1]!=row["source"] or digest(ink.source(*(donor[k] for k in ink.FIELDS)))!=donor["source"]:
            raise ValueError("TRAIN source differs")
        exchange = ink.source(row["head"],row["base"],row["affix"],donor["base_gloss"])
        targets = [dense.target_words(ink.answer(w)) for w in row["definitions"]]
        cases["original"].append((png,targets))
        cases["exchanged"].append((exchange,targets))
    if hashes!=json.loads(PRIOR.read_bytes())["source_sha256"]:
        raise ValueError("Expected identical prior TRAIN roster")
    return cases,hashes


def prefix_decisions(model,cases):
    output = []
    for png,senses in cases:
        roles = dense.Roles(dense.Page.read(png),model.mode)
        for sense in senses:
            state = dense.START
            for w in (*sense,None):
                output.append(model.choose(roles,state))
                if w is not None:
                    state = roles.advance(state,w,model.vocabulary)
    return output


def worker(conn,kind,mode,cases):
    cls = dense.Model if kind=="dense" else sparse.SparseModel
    start = perf_counter()
    model = cls.load(MODEL,mode)
    conn.send(dict(load_seconds=perf_counter()-start,index_seconds=getattr(model,"index_seconds",0.),
                   count_groups=len(getattr(model,"_groups",())),rss_after_load_kib=rss()))
    while True:
        task,arm = conn.recv()
        if task=="end":
            conn.send(dict(warm_rss_kib=rss(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            return
        rows = cases["exchanged" if arm=="exchanged" else "original"]
        if task=="reference":
            conn.send(prefix_decisions(model,rows))
        elif task=="predict":
            # No digest, IPC or reference inspection is inside the timing.
            cpu,start = process_time(),perf_counter()
            results = [model.predict(png) for png,_ in rows]
            elapsed,cpu_time = perf_counter()-start,process_time()-cpu
            conn.send((results,elapsed,cpu_time))
        else:
            raise ValueError(task)


def run_mode(mode,cases):
    workers,conns,metadata,outputs = {},{},{},{}
    ctx = mp.get_context("spawn")
    try:
        for kind in ("dense","sparse"):
            parent,child = ctx.Pipe()
            proc = ctx.Process(target=worker,args=(child,kind,mode,cases))
            proc.start()
            child.close()
            workers[kind],conns[kind] = proc,parent
            metadata[kind] = parent.recv()

        for arm in (("ordered","exchanged") if mode=="ordered" else (mode,)):
            warm = {}
            reference = {}
            for kind,conn in conns.items():
                conn.send(("reference",arm))
                reference[kind] = conn.recv()
                conn.send(("predict",arm))
                warm[kind] = conn.recv()[0]
            assert reference["dense"]==reference["sparse"]
            assert warm["dense"]==warm["sparse"]
            baseline = warm["dense"]
            times,cpus = {"dense":[],"sparse":[]},{"dense":[],"sparse":[]}
            for i in range(5):
                order = ("dense","sparse") if i%2==0 else ("sparse","dense")
                for kind in order:
                    conns[kind].send(("predict",arm))
                    records,seconds,cpu = conns[kind].recv()
                    if records!=baseline:
                        raise ValueError(f"{mode} {arm} {kind} complete output mismatch in pass {i}")
                    times[kind].append(seconds)
                    cpus[kind].append(cpu)
            outputs[arm] = dict(sources=len(baseline),reference_decisions=len(reference["dense"]),
                                stops=dict(Counter(r["stop"] for r in baseline)),word_count=sum(r["length"] for r in baseline),
                                output_png_sha256=[digest(r["png"]) for r in baseline],wall_seconds=times,cpu_seconds=cpus,
                                dense_over_sparse=statistics.median(times["dense"])/statistics.median(times["sparse"]))
        for kind,conn in conns.items():
            conn.send(("end",None))
            metadata[kind].update(conn.recv())
            workers[kind].join()
            if workers[kind].exitcode!=0:
                raise ValueError("Timing process failed")
    finally:
        for proc in workers.values():
            if proc.is_alive():
                proc.terminate()
            proc.join()
        for conn in conns.values():
            conn.close()
    return outputs,metadata


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    group = Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    if len(os.sched_getaffinity(0))!=1 or int((group/"memory.max").read_text())>2*2**30 or (group/"memory.swap.max").read_text().strip()!="0":
        raise RuntimeError("Requires a pinned CPU, 2 GiB or less, zero swap")
    manifest = MODEL/"fit.json"
    if digest(manifest.read_bytes())!=FIT:
        raise ValueError("Unexpected frozen count model")
    fit = json.loads(manifest.read_bytes())
    if digest(Path(dense.__file__).read_bytes())!=fit["bindings"]["ilm/definition_count.py"]:
        raise ValueError("Primary decoder changed")
    cases,ids = make_cases()
    arms,processes = {},{}
    for mode in ("ordered","bag","plain"):
        out,processes[mode] = run_mode(mode,cases)
        arms.update(out)
    totals = {kind:[sum(o["wall_seconds"][kind][i] for o in arms.values()) for i in range(5)]
              for kind in ("dense","sparse")}
    receipt = dict(fit_sha256=FIT,source_sha256=ids,model_files=fit["files"],arms=arms,processes=processes,
                   five_complete_passes_seconds=totals,
                   dense_over_sparse=statistics.median(totals["dense"])/statistics.median(totals["sparse"]),
                   code_sha256={str(p):digest(p.read_bytes()) for p in [Path(__file__).resolve().relative_to(Path.cwd()),
                                Path("ilm/definition_count_sparse.py"),Path("ilm/definition_count.py"),
                                Path("tests/test_definition_count_sparse.py"),Path("references/definition_count_sparse_protocol.md")]},
                   affinity=sorted(os.sched_getaffinity(0)),group_memory_peak_bytes=int((group/"memory.peak").read_text()),
                   group_swap_peak_bytes=int((group/"memory.swap.peak").read_text()))
    args.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
