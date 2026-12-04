"""Compile the MED residual model from physical TRAIN opening glyphs only."""
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from ilm.shuowen_context_reader import Model as LanguageModel
from ilm.shuowen_physical_escape import Model, events, image_cost, residual_costs
from scripts.fit_shuowen_context_reader import digest, encoded, verify


DEST = Path("models/shuowen_physical_escape")
LANG = Path("models/shuowen_context_reader")
OLD = Path("models/seal_radical_writer")
PINS = {
    str(LANG/"fit.json"):"eb10ea69b055152a88151b9dcec25b1dcf2ed602bf91b6f5707cfa1645ed20d5",
    str(OLD/"fit.json"):"af2b4d10d64bf4df46ff68de31f169893a96286cffcdb50f45c71af30592ed0b",
    "references/shuowen_physical_escape_protocol.md":"386abb40fca9fc170ffb22761dc536eb4e3c0647b411a8a0c0c70e93d254fa9a",
}


def main():
    started, cpu = perf_counter(), process_time()
    if DEST.exists():
        raise FileExistsError(DEST)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    limits = {k:(cg/k).read_text().strip() for k in ("cpu.max","memory.max","memory.swap.max")}
    cpus = sorted(os.sched_getaffinity(0))
    quota, period = limits["cpu.max"].split()
    verify(len(cpus)==1 and int(quota)<=int(period) and int(limits["memory.max"]) <= 2**31
           and limits["memory.swap.max"]=="0" and not os.environ.get("CUDA_VISIBLE_DEVICES"), limits)
    pins = dict(PINS)
    for directory in (LANG,OLD):
        path = directory/"fit.json"
        verify(digest(path) == pins[str(path)], path)
        for name, sha in json.loads(path.read_bytes())["files"].items():
            pins[str(directory/name)] = sha
    for p in ("ilm/shuowen_context_reader.py","ilm/shuowen_physical_escape.py","scripts/read_seal_physical.py",
              "scripts/fit_shuowen_physical_escape.py","tests/test_shuowen_physical_escape.py"):
        pins[p] = digest(p)
    for p, wanted in pins.items():
        verify(digest(p)==wanted, p)
    original = LanguageModel.load()
    multiplicities = Counter()
    with gzip.open(OLD/"clauses.json.gz","rt") as f:
        rows = json.load(f)
    for row in rows:
        verify(row["gloss"].endswith("也"), row["id"])
        multiplicities.update(original.ink.keys[c] for c in row["gloss"][:-1])
    total = sum(multiplicities.values())
    with gzip.open(LANG/"counts.json.gz","rt") as f:
        language_counts = json.load(f)
    inherited = Counter()
    for slots in language_counts["radicals"].values():
        for counts in slots:
            inherited.update(counts)
    verify(len(rows)==5626 and multiplicities == inherited and sorted(multiplicities)==original.keys
           and len(original.keys)==2967 and total == 10286, "Different FIT exposures")
    before, before_cpu = perf_counter(), process_time()
    local = np.zeros((1024,256), dtype=np.uint32)
    for key, n in multiplicities.items():
        ink = original.ink.palette[key]
        verify(sha256(ink).hexdigest()==key, key)
        context, residual = events(ink)
        np.add.at(local, (context,residual), n)
    pooled = local.sum(axis=0, dtype=np.uint32)
    verify(int(pooled.sum())==1023*total, "Wrong total residual updates")
    table_wall, table_cpu = perf_counter()-before, process_time()-before_cpu
    before, before_cpu = perf_counter(), process_time()
    costs = residual_costs(local, pooled)
    prior = np.array([image_cost(costs,original.ink.palette[k]) for k in original.keys], dtype=np.float64)
    prior_wall, prior_cpu = perf_counter()-before, process_time()-before_cpu
    error = float(np.max(np.abs(np.exp2(-costs).sum(axis=1)-1)))
    verify(error<1e-12 and np.all(prior>=8), "Invalid probability law")
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        root=Path(tmp)/DEST.name
        root.mkdir()
        np.savez_compressed(root/"prior.npz",local_counts=local,global_counts=pooled,fitted_image_bits=prior)
        fit = dict(format="shuowen-med-glyph-v1", bindings=pins, files={"prior.npz":digest(root/"prior.npz")},
                   key_order_sha256=sha256("\n".join(original.keys).encode("ascii")).hexdigest(),
                   counts=dict(openings=len(rows),body_occurrences=total,body_tiles=len(original.keys),
                               literal_pixels=total,weighted_residual_updates=1023*total,
                               unique_tile_residuals=1023*len(prior),contexts_observed=int(np.any(local,axis=1).sum()),
                               observed_context_residuals=int(np.count_nonzero(local))),
                   prior_bits=dict(min=float(prior.min()),max=float(prior.max()),max_normalization_error=error),
                   timing=dict(table_wall_s=table_wall, table_cpu_s=table_cpu, prior_wall_s=prior_wall, prior_cpu_s=prior_cpu))
        (root/"fit.json").write_bytes(encoded(fit))
        restored=Model.load(root)
        state=dict(mode="context",context_keys=[],q=None)
        answer=restored.free(state)
        tiles=[original.ink.palette[k] for k in answer["body_keys"]]
        check=restored.score_details(state,tiles)
        verify(check["bits"]==answer["bits"] and all(restored.image_bits(t)==b for t,b in zip(tiles,check["image_bits"])),
               "Restored physical score differs")
        fit.update(resources=dict(cpu=cpus,limits=limits,wall_s=perf_counter()-started,cpu_s=process_time()-cpu,
                                  peak_bytes=int((cg/"memory.peak").read_text())),
                   empty_context_fit_probe=dict(gloss=answer["gloss"],png=sha256(answer["png"]).hexdigest(),**check))
        (root/"fit.json").write_bytes(encoded(fit))
        root.rename(DEST)
    print(digest(DEST/"fit.json"), fit["counts"], fit["prior_bits"],fit["timing"],fit["resources"])


if __name__ == "__main__":
    main()
