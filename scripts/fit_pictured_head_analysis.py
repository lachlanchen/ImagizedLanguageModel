"""Fit signed native edge edits once and independently recount the entire rule table."""
import argparse
from collections import defaultdict
import fcntl
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from PIL import Image

from ilm import derivative_ink as ink
from ilm import pictured_head_analysis as model
from scripts.etym import affix_definition_data as data


ROOT = model.ROOT
EVIDENCE = ROOT / "references/evidence/pictured_head_analysis"
PRIVATE = ROOT / "artifacts/pictured_head_analysis"
BINDINGS = [Path(model.__file__), Path(ink.__file__), Path(__file__), Path(data.__file__),
            ROOT/"scripts/read_pictured_head_analysis.py", ROOT/"tests/test_pictured_head_analysis.py",
            ROOT/"references/pictured_head_analysis_protocol.md",
            ROOT/"references/pictured_head_analysis_fit_conventions.md",
            data.RECEIPT, data.PUBLIC/"fit.jsonl.gz", model.WORDNET]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def limits():
    cgroup = Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    quota, period = (cgroup/"cpu.max").read_text().split()
    memory = (cgroup/"memory.max").read_text().strip()
    if (len(os.sched_getaffinity(0)) != 1 or quota == "max" or int(quota) > int(period)
        or memory == "max" or int(memory) > 2*2**30 or (cgroup/"memory.swap.max").read_text().strip() != "0"):
        raise ValueError("Expected one CPU, at most 2 GiB and no swap")
    return cgroup


def independent_recount(rows, state):
    """String-space LCP and ordinary slicing, independent of the native-key fitter."""
    global_families, families = defaultdict(set), defaultdict(set)
    witnesses, enrolled = {}, {}
    for row_id, group, h, b, a in rows:
        head, base, affix = (model.spelling(x) for x in (h,b,a))
        prefix = affix[-1] == "-"
        x, y = (head[::-1], base[::-1]) if prefix else (head, base)
        common = os.path.commonprefix([x, y])
        i = len(common)
        if head == base or i < 2 or len(x)-i > 12 or len(y)-i > 8:
            continue
        rule = (prefix, x[i:], y[i:], affix)
        global_families[rule].add(group)
        enrolled[row_id] = prefix
        for length in range(min(8, len(x))+1):
            key = (x[-length:] if length else "", rule)
            families[key].add(group)
            if key not in witnesses or witnesses[key] > row_id:
                witnesses[key] = row_id
    rules = []
    for prefix, old, new, affix, count in state["rules"]:
        rule = (prefix, *(model.spelling(bytes.fromhex(value)) for value in (old, new, affix)))
        if len(global_families.pop(rule)) != count:
            raise ValueError("Global rule support differs")
        rules.append(rule)
    for ending, n, count, witness in state["keys"]:
        key = model.spelling(bytes.fromhex(ending)), rules[n]
        if len(families.pop(key)) != count or witnesses.pop(key) != witness:
            raise ValueError("Key support or chosen FIT witness differs")
    if global_families or families or witnesses:
        raise ValueError("Fitted state omitted an admitted rule or key")
    return enrolled


def read_pages():
    records, addresses, examples = [], {}, {}
    for row in data.train():
        rid, family = row["id"], row["group"]
        if rid in addresses:
            raise ValueError("Duplicate FIT row")
        original = ink.source(*(row[k] for k in ink.FIELDS))
        page_hash = model.digest(original)
        if page_hash != row["source"]:
            raise ValueError("FIT page failed original PNG authentication")
        head, base, affix = model.native_rows(original, 4)
        if [model.spelling(v) for v in (head, base, affix)] != [row[k] for k in ("head","base","affix")]:
            raise ValueError("Primary optical fields differ from the original FIT source")
        records.append((rid, family, head, base, affix))
        addresses[rid] = (family, page_hash)
        observed = model.operation(head, base, affix)
        if observed is not None:
            direction = observed[1].prefix
            if direction not in examples or rid < examples[direction][0]:
                with Image.open(BytesIO(original)) as im:
                    crop = im.crop((0,0,len(head)*ink.WIDTH,ink.HEIGHT))
                out = BytesIO()
                crop.save(out,format="PNG",compress_level=4)
                examples[direction] = (rid, out.getvalue())
    if len(records) != 7754:
        raise ValueError("Incorrect registered FIT enrollment")
    return records, addresses, examples


def verify_cli(stage, examples, addresses, enrolled, directory):
    reader = model.JointReader.load(stage)
    samples = {}
    for prefix, (rid, png) in examples.items():
        if rid != min(i for i, p in enrolled.items() if p == prefix):
            raise ValueError("Wrong FIT example selection")
        direction = "prefix" if prefix else "suffix"
        path = directory/(direction+"_head.png")
        path.write_bytes(png)
        sample = dict(id=rid, group=addresses[rid][0], full_page_sha256=addresses[rid][1],
                      head_png_sha256=model.digest(png), arms={})
        for arm in ("joint", "literal"):
            start = perf_counter()
            response = subprocess.check_output([sys.executable,"-m","scripts.read_pictured_head_analysis",
                                                "--source",str(path),"--arm",arm,"--model",str(stage)],
                                               cwd=ROOT)
            seconds = perf_counter()-start
            result = json.loads(response)
            if result != reader.predict(png, arm):
                raise ValueError("Fresh CLI disagrees with loaded runtime")
            write(directory/(direction+"_"+arm+".json"), result)
            sample["arms"][arm] = dict(cli_wall_seconds=seconds, status=result["status"],
                                       answer_sha256=model.digest(response))
        samples[direction] = sample
    return samples


def run():
    limits_dir = limits()
    if model.MODEL.exists() or EVIDENCE.exists():
        raise FileExistsError("Fitted model or evidence already exists")
    start, cpu = perf_counter(), process_time()
    prep = data.manifest()
    bindings = {str(p.resolve().relative_to(ROOT)):model.digest(p.read_bytes()) for p in BINDINGS}
    if bindings[str(model.WORDNET.relative_to(ROOT))] != model.WORDNET_SHA:
        raise ValueError("Wrong WordNet release")
    font = model.digest(Path(ink.FONTS["primary"]).read_bytes())
    if font != prep["font_sha256"]:
        raise ValueError("Wrong primary font")
    rows, addresses, examples = read_pages()
    state = model.fit_counts(rows)
    enrolled = independent_recount(rows, state)
    state["witnesses"] = {key:addresses[key] for key in sorted({r[-1] for r in state["keys"]})}
    with TemporaryDirectory(dir=PRIVATE) as temporary:
        tmp = Path(temporary)
        stage, evidence = tmp/"model", tmp/"evidence"
        stage.mkdir()
        evidence.mkdir()
        raw = gzip.compress(json.dumps(state, separators=(",",":"), sort_keys=True).encode(), mtime=0)
        (stage/"rules.json.gz").write_bytes(raw)
        receipt = dict(bindings=bindings, font_sha256=font, files={"rules.json.gz":model.digest(raw)},
                       serialized_rule_bytes=len(raw), fit_rows=len(rows), admitted_rows=len(enrolled),
                       fit_families=len({r[1] for r in rows}), rules=len(state["rules"]),
                       key_rule_entries=len(state["keys"]), distinct_witnesses=len(state["witnesses"]),
                       count_and_recount_wall_seconds=perf_counter()-start,
                       count_and_recount_cpu_seconds=process_time()-cpu)
        write(stage/"fit.json", receipt)
        samples = verify_cli(stage, examples, addresses, enrolled, evidence)
        peak = int((limits_dir/"memory.peak").read_text())
        swap = int((limits_dir/"memory.swap.peak").read_text())
        if swap:
            raise ValueError("Unexpected swap during fit")
        write(evidence/"fit_replay.json",
              dict(fit_sha256=model.digest((stage/"fit.json").read_bytes()), assets=receipt["files"],
                   checks=dict(authenticated_original_pages=len(rows),recounted_global_rules=len(state["rules"]),
                               recounted_local_rules_and_witnesses=len(state["keys"]),fresh_cli_replays=4),
                   examples=samples, affinity=sorted(os.sched_getaffinity(0)), memory_peak_bytes=peak,
                   swap_peak_bytes=swap, elapsed_seconds=perf_counter()-start,
                   cgroup_cpu_usage=(limits_dir/"cpu.stat").read_text().splitlines(),
                   examples_files={p.name:model.digest(p.read_bytes()) for p in sorted(evidence.iterdir())}))
        stage.rename(model.MODEL)
        evidence.rename(EVIDENCE)
    print(model.digest((model.MODEL/"fit.json").read_bytes()), flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE/"fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
