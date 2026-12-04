"""Measure true-prefix language loss, including EOS, on every internal evaluation sense."""

import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from ilm import definition_count as language
from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.freeze_definition_count import donor_for
from scripts.train_definition_count import FIT, encode, source_image


OUT = data.NATIVE.with_name("definition_count_loss")
ARMS = (*language.MODES, "exchanged")


def summarize(rows, seed):
    families = defaultdict(list)
    for row in rows:
        families[row["group"]].append(row)
    group_order = sorted(families)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(len(families), size=(10000, len(families)), dtype=np.int32)
    cells = sum(r["cells_with_eos"] for r in rows)
    result = dict(rows=len(rows), families=len(families), cells_with_eos=cells,
                  senses=sum(len(r["senses"]) for r in rows), word_decisions=sum(r["decisions"] for r in rows), arms={})
    macro = {}
    for arm in ARMS:
        bits = sum(r["bits"][arm] for r in rows)
        means = np.asarray([np.mean([r["bits"][arm]/r["cells_with_eos"] for r in families[g]])
                            for g in group_order])
        macro[arm] = means
        result["arms"][arm] = dict(bits=bits, bits_per_cell=bits/cells, equal_family_bpc=float(means.mean()))
    result["comparisons"] = {}
    for arm in ARMS:
        if arm == "ordered":
            continue
        diff = macro[arm] - macro["ordered"]
        lo, hi = np.quantile(diff[draws].mean(axis=1), [0.025,0.975])
        result["comparisons"][arm] = dict(ordered_saves_bpc=float(diff.mean()), ci95=[float(lo),float(hi)])
    return result


def run(native_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    native = old.read(data.NATIVE/"freeze.json", native_sha)
    data.authorize_references(native_sha)
    before, cpu = perf_counter(), process_time()
    models = {mode:language.Model.load(FIT,mode) for mode in language.MODES}
    train_cues = {r["base_gloss"] for r in data.train()}
    all_rows, summaries = [], {}
    for split, seed in zip(data.SPLITS,(20261214,20261215),strict=True):
        sources = list(data.sources(split))
        measured = []
        for i, (src, ref) in enumerate(zip(sources,data.references(split,native_sha),strict=True)):
            old.check(src["id"] == ref["id"],"Mismatched sense address")
            donor = donor_for(sources,i)
            page = language.Page.read(source_image(src))
            swap = language.Page.read(source_image(src,donor["base_gloss"]))
            senses = []
            for text in ref["definitions"]:
                png = ink.answer(text)
                words = language.target_words(png)
                scores = {m:models[m].score(page,words) for m in language.MODES}
                scores["exchanged"] = models["ordered"].score(swap,words)
                old.check(all(np.isfinite(x) and x > 0 for x in scores.values()),"Invalid sequence probability")
                cells = sum(map(len,words)) + max(0,len(words)-1) + 1
                old.check(cells == len(text)+1, "Cell accounting mismatch")
                senses.append(dict(target=old.digest(png), bits=scores, cells_with_eos=cells,
                                   decisions=len(words)+1, training_base_gloss_match=text in train_cues))
            measured.append(dict(id=src["id"],group=src["group"],source=src["source"],donor_id=donor["id"],
                                 split=split, senses=senses, bits={m:sum(s["bits"][m] for s in senses) for m in ARMS},
                                 cells_with_eos=sum(s["cells_with_eos"] for s in senses),decisions=sum(s["decisions"] for s in senses)))
        all_rows.extend(measured)
        summaries[split] = summarize(measured,seed)
    passed = all(v["ci95"][0]>0 for s in summaries.values() for v in s["comparisons"].values())
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"scored"
        stage.mkdir()
        ledger=stage/"rows.jsonl.gz"
        ledger.write_bytes(gzip.compress(b"".join(map(encode,all_rows)),mtime=0))
        result=dict(native_sha256=native_sha, fit_sha256=native["bindings"][str((FIT/"fit.json").relative_to(old.ROOT))],
                    score_code_sha256=old.sha(Path(__file__)), ledger_sha256=old.sha(ledger), splits=summaries, passed=passed,
                    elapsed=perf_counter()-before,cpu_seconds=process_time()-cpu,affinity=sorted(os.sched_getaffinity(0)),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage/"result.json").write_bytes(encode(result))
        stage.rename(OUT)
    return old.sha(OUT/"result.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha",required=True)
    print(run(p.parse_args().native_sha),flush=True)
