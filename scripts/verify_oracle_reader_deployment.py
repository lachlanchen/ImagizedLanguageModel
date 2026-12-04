"""Replay the two pictured-source CLIs on mechanically selected original OBIMD strips."""

import argparse
from base64 import b64decode
from collections import Counter
import gzip
from hashlib import sha256
from html.parser import HTMLParser
from importlib import metadata
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from scipy.linalg import cho_factor, cho_solve
import torch

from ilm.hyz_factual_reader import PicturedFacts, QUESTIONS
from ilm.oracle_account_reader import Reader, VIEWS
from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
SIGN = Path("models/oracle_account_reader")
FACT = Path("models/hyz_factual_reader")
RELEASE = Path("references/evidence/oracle_account_reading")
FROZEN_FACT = Path("references/evidence/hyz_pictured_facts/freeze.json")
CODES = Path("references/evidence/schwartz_proposition/features.jsonl.gz")
RESULT = Path("references/evidence/oracle_reader_deployment/receipt.json")
PINS = {
    SIGN/"fit.json": "7af775ea19fb3225d561165277673b9ee683a1079ee33e161d272f028e4ebb25",
    FACT/"fit.json": "c4b9d6d72affe9b063ffa10196c452ae03e5fb6fabea7aacf41242f7d39b5349",
    RELEASE/"freeze.json": "ea7f05f57df54cac48f910c7aa6b593e471da7679049c158b5736dabbab6a3f0",
    FROZEN_FACT: "573b6ee6b6b34f30f0fe4a633651c27bd80b8802848f92f311cbb3f1d6ddd177",
}


def digest(raw):
    return sha256(raw).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def logical_bytes(files):
    sizes = {str(p): (ROOT / p).stat().st_size for p in files}
    return dict(files=sizes, bytes=sum(sizes.values()))


def packages(direct):
    """Measure installed logical files for imports plus their required marked extras."""
    direct = sorted(map(canonicalize_name, direct))
    todo = [(name, "") for name in direct]
    visited, dists, extras, missing = set(), {}, {}, set()
    while todo:
        name, extra = todo.pop()
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing.add(name)
            continue
        dists[name] = dist
        if extra:
            extras.setdefault(name, set()).add(extra)
        for requirement in map(Requirement, dist.requires or ()):
            if not requirement.marker or requirement.marker.evaluate({"extra": extra}):
                child = canonicalize_name(requirement.name)
                todo.extend((child, e) for e in ("", *requirement.extras))
    unique, direct_paths, details = {}, set(), {}
    for name, dist in sorted(dists.items()):
        record = dist.read_text("RECORD")
        if record is not None:
            inventory = "wheel RECORD"
            paths = [Path(dist.locate_file(f)) for f in dist.files]
        else:
            manifests = list((Path(sys.prefix) / "conda-meta").glob(f"{name}-{dist.version}-*.json"))
            if len(manifests) != 1:
                raise RuntimeError(f"No unique installed file manifest for {name}")
            inventory = "conda manifest"
            paths = [Path(sys.prefix)/f for f in json.loads(manifests[0].read_bytes())["files"]]
        sizes, absent = {}, 0
        for path in paths:
            path = Path(os.path.abspath(path))
            if path.is_file():
                sizes[path] = path.stat().st_size
            else:
                absent += 1
        unique.update(sizes)
        if name in direct:
            direct_paths.update(sizes)
        details[name] = dict(version=dist.version, inventory=inventory, files=len(sizes),
                             absent_manifest_paths=absent, bytes=sum(sizes.values()),
                             required_extras=sorted(extras.get(name, ())))
    return dict(direct=direct, installed=details, unavailable=sorted(missing),
                direct_unique_bytes=sum(unique[p] for p in direct_paths),
                closure_unique_bytes=sum(unique.values()), paths=len(unique))


class ReadingTable(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.images, self.rows = [], []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            mime, payload = dict(attrs)["src"].split(",", 1)
            assert mime == "data:image/png;base64"
            self.images.append(b64decode(payload, validate=True))
        elif tag == "tr":
            self.rows.append([])
        elif tag in ("th", "td"):
            self.cell = []

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self.rows[-1].append("".join(self.cell))
            self.cell = None


def invoke(module, arguments):
    start = perf_counter()
    process = subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                             cwd=ROOT, check=True, capture_output=True)
    return process.stdout, perf_counter() - start


def verify_sign(out, split, row, emissions, archive, labels):
    records = []
    for view in VIEWS:
        root = out / SIGN / "examples" / split
        root.mkdir(parents=True, exist_ok=True)
        png, result_path, html = [root / (view + ext) for ext in (".png", ".json", ".html")]
        raw = data.strip(row, view)
        assert digest(raw) == row["sources"][view] == emissions["views"][view]["source"]
        png.write_bytes(raw)
        _, seconds = invoke("scripts.read_oracle_account", ["--source", png, "--view", view, "--method", "context",
                                                          "--output", result_path, "--html", html])
        result = json.loads(result_path.read_bytes())
        release = emissions["views"][view]["methods"]["context"]
        assert all(result[key] == release[key] for key in ("ids", "confidence", "digest"))
        member = f'{row["id"]}/{view}/context.npy'
        array = np.load(BytesIO(archive.read(member)), allow_pickle=False)
        assert array.dtype.str == "<f8" and array.shape == (len(row["cells"]), len(labels))
        assert digest(np.ascontiguousarray(array).tobytes()) == result["digest"]
        assert result["confidence"] == array.max(axis=1).tolist()
        picked = [labels[i] for i in array.argmax(axis=1)]
        assert [v["id"] for v in picked] == result["ids"]
        assert [v["readings"] for v in picked] == result["readings"]
        parsed = ReadingTable()
        parsed.feed(html.read_text())
        assert parsed.images == [raw] and parsed.rows[0] == ["Position", "Sign ID", "Training readings (counts)", "Probability"]
        assert parsed.rows[1:] == [[str(i+1), sign, " · ".join(f"{char} ({n})" for char,n in chars), f"{prob:.3f}"]
                                  for i,(sign,chars,prob) in enumerate(zip(result["ids"], result["readings"], result["confidence"], strict=True))]
        records.append(dict(collection=split, id=row["id"], view=view, positions=len(picked),
                            classes=len(labels), probability_member=member, probability_sha256=result["digest"],
                            png=str(png.relative_to(out)), source_sha256=digest(raw), ids=result["ids"],
                            json_sha256=data.hash_file(result_path), html_sha256=data.hash_file(html),
                            cold_cli_seconds=seconds))
    return records


def independent_terms(seq):
    bag = Counter()
    for width in (1, 2, 3):
        for i in range(len(seq) - width + 1):
            bag[("gram", *seq[i:i+width])] += 1
    if seq:
        bag[("first", seq[0])] += 1
        bag[("last", seq[-1])] += 1
    return bag


def reconstruct_field(sequences, targets, query):
    """Solve the 95-account rule in the dual, without the deployed fitted coefficients."""
    if not targets:
        return [], np.empty(0)
    bags = [independent_terms(seq) for seq in sequences]
    df = Counter(term for bag in bags for term in bag)
    terms = sorted(df)
    idf = np.array([1 + np.log((len(bags)+1)/(df[t]+1)) for t in terms])
    def vector(bag):
        vals = np.array([bag[t] for t in terms]) * idf
        length = np.linalg.norm(vals)
        return vals / length if length else vals
    design = np.stack([vector(b) for b in bags])
    categories = sorted(set(targets), key=str.encode)
    indicator = (np.array(targets)[:, None] == np.array(categories)[None, :]).astype(np.float64)
    prior = indicator.mean(axis=0)
    gram = design @ design.T + 0.25 * np.eye(len(bags))
    dual = cho_solve(cho_factor(gram, lower=True), design @ vector(independent_terms(query)))
    return categories, prior + dual @ (indicator - prior)


def shipped_scores(state, query):
    if not state["classes"]:
        return np.empty(0)
    terms = independent_terms(query)
    vec = np.array([terms[tuple(t)] for t in state["terms"]]) * np.array(state["idf"])
    length = np.linalg.norm(vec)
    if length:
        vec /= length
    return np.array(state["prior"]) + vec @ np.array(state["coef"])


def verify_facts(out, rows, predictions, source, weights):
    first = rows[0]
    results = []
    for view in VIEWS:
        example = out / FACT / "examples" / "hd34_group0"
        assert (source["piece"], source["group"]) == (first["piece"], first["group_index"])
        example.mkdir(parents=True, exist_ok=True)
        png = example / (view + ".png")
        raw = data.strip(source, view)
        assert digest(raw) == source["sources"][view]
        png.write_bytes(raw)
        key = lambda r: f'{r["piece"]}/{r["group_index"]}'
        def ids(r):
            return predictions[key(r)]["views"][view]["methods"]["context"]["ids"]
        query = ids(first)
        assert predictions[key(first)]["views"][view]["source"] == digest(raw)
        for field, prompt in QUESTIONS.items():
            admitted = [r for r in rows if field in r["features"]]
            cats, scores = reconstruct_field([ids(r) for r in admitted],
                                             [r["features"][field] for r in admitted], query)
            state = weights[view][field]
            assert cats == state["classes"]
            discrepancy = float(np.max(np.abs(scores - shipped_scores(state, query)), initial=0))
            assert discrepancy < 1e-10
            winner = None
            if cats:
                highest = scores.max()
                winner = cats[np.flatnonzero(scores >= highest - 1e-12 * max(1, abs(highest)))[0]]
            stdout, seconds = invoke("scripts.read_hyz_fact", ["--source", png, "--view", view, "--question", field])
            answer = json.loads(stdout)
            assert answer == dict(question=prompt, answer=winner, display=winner.replace("_", " ") if winner else "Unavailable",
                                  view=view, sign_ids=query, source_sha256=digest(raw))
            if field == "topic":
                (example / (view + ".topic.json")).write_bytes(stdout)
            results.append(dict(field=field, view=view, answer=winner, png=str(png.relative_to(out)),
                                source_sha256=digest(raw), cli_sha256=digest(stdout), admitted_accounts=len(admitted),
                                coded_on_example=field in first["features"], classes=len(cats),
                                max_abs_score_error=discrepancy, cold_cli_seconds=seconds))
    return results


def warm_times(out, sign_cases, fact_cases):
    start = perf_counter()
    reader = Reader.load()
    sign_load = perf_counter() - start
    start = perf_counter()
    facts = PicturedFacts.load()
    fact_load = perf_counter() - start
    def sign(raw, case):
        dist = reader.analyze(raw, case["view"])["context"]
        rec = reader.summarize(dist)
        rec["readings"] = [reader.readings[i] for i in dist.argmax(1)]
        return rec
    def fact(raw, case):
        return facts.answer(raw, case["view"], case["field"])
    by_kind = {}
    for kind, cases, run in [("sign", sign_cases, sign), ("fact", fact_cases, fact)]:
        inputs = [(out / c["png"]).read_bytes() for c in cases]
        for c, raw in zip(cases, inputs, strict=True):
            rec = run(raw, c)
            if kind == "sign":
                assert rec == json.loads((out / c["png"]).with_suffix(".json").read_bytes())
            else:
                assert digest((json.dumps(rec, ensure_ascii=False, indent=2)+"\n").encode()) == c["cli_sha256"]
        per_case = [[] for _ in cases]
        for repeat in range(7):
            for i in (range(len(cases)) if repeat % 2 == 0 else reversed(range(len(cases)))):
                start = perf_counter()
                run(inputs[i], cases[i])
                per_case[i].append(perf_counter()-start)
        for c, ts in zip(cases, per_case, strict=True):
            c["warm_api_seconds"] = ts
        by_kind[kind] = dict(cold_cli_median_seconds=median(c["cold_cli_seconds"] for c in cases),
                             warm_api_median_seconds=median(x for ts in per_case for x in ts))
    return dict(warm_process_load_seconds=dict(sign=sign_load, fact=fact_load), by_reader=by_kind)


def run(out):
    if len(os.sched_getaffinity(0)) != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use one CPU affinity and set CUDA_VISIBLE_DEVICES to an empty string")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Supply a fresh output directory for the reconstructed examples and receipt")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for p, pin in PINS.items():
        assert data.hash_file(ROOT/p) == pin
    sign_freeze = json.loads((ROOT/RELEASE/"freeze.json").read_bytes())
    fact_pins = json.loads((ROOT/FROZEN_FACT).read_bytes())["bindings"]
    assert data.hash_file(ROOT/CODES) == fact_pins[str(CODES)]
    assert fact_pins[str(RELEASE/"freeze.json")] == PINS[RELEASE/"freeze.json"]
    for p in (ROOT/"ilm/hyz_factual_reader.py", ROOT/"scripts/read_hyz_fact.py"):
        assert data.hash_file(p) == fact_pins[str(p.relative_to(ROOT))]
    with gzip.open(ROOT/SIGN/"labels.json.gz", "rt") as f:
        labels = json.load(f)
    bindings = {str(k): v for k, v in PINS.items()}
    bindings[str(CODES)] = fact_pins[str(CODES)]
    facts_meta = json.loads((ROOT/FACT/"fit.json").read_bytes())
    assert facts_meta["sign_model_sha256"] == PINS[SIGN/"fit.json"] and facts_meta["fold_freeze_sha256"] == PINS[FROZEN_FACT]
    for folder in (SIGN, FACT):
        meta = json.loads((ROOT/folder/"fit.json").read_bytes())
        for name, pin in meta["files"].items():
            assert data.hash_file(ROOT/folder/name) == pin
            bindings[str(folder/name)] = pin
    sign_results = []
    for split in ("heji", "huadong"):
        source = next(iter(data.roster(split)))
        src = data.PUBLIC / f"{split}.sources.jsonl.gz"
        assert data.hash_file(src) == json.loads((data.PUBLIC/"preparation.json").read_bytes())["files"][src.name]
        bindings[str(src.relative_to(ROOT))] = data.hash_file(src)
        emitted = ROOT / RELEASE / f"{split}.emissions.jsonl.gz"
        assert data.hash_file(emitted) == sign_freeze["files"][emitted.name]
        first_emission = next(iter(data.jsonlines(emitted)))
        assert source["id"] == first_emission["id"]
        bank_name = f"artifacts/oracle_account_probabilities/{split}.zip"
        assert data.hash_file(ROOT/bank_name) == sign_freeze["probabilities"][bank_name]
        bindings[str(emitted.relative_to(ROOT))] = sign_freeze["files"][emitted.name]
        bindings[bank_name] = sign_freeze["probabilities"][bank_name]
        with ZipFile(ROOT/bank_name) as archive:
            sign_results.extend(verify_sign(out, split, source, first_emission, archive, labels))
    rows = sorted(data.jsonlines(ROOT/CODES), key=lambda r:(int(r["piece"][2:]), r["group_index"]))
    ids = {f'{r["piece"]}/{r["group_index"]}' for r in rows}
    assert len(rows) == len(ids) == facts_meta["accounts"] == 95
    first = rows[0]
    address = f'{first["piece"]}/{first["group_index"]}'
    assert address == "HD34/0"
    sources = {r["id"]:r for r in data.roster("huadong") if r["id"] in ids}
    predicted = {r["id"]:r for r in data.jsonlines(ROOT/RELEASE/"huadong.emissions.jsonl.gz") if r["id"] in ids}
    assert ids == set(sources) == set(predicted)
    for key in ids:
        for view in VIEWS:
            assert sources[key]["sources"][view] == predicted[key]["views"][view]["source"]
    with gzip.open(ROOT/FACT/"facts.json.gz", "rt") as stream:
        weights = json.load(stream)
    fact_results = verify_facts(out, rows, predicted, sources[address], weights)
    timing = warm_times(out, sign_results, fact_results)
    sign_files = [SIGN/n for n in ("fit.json", "labels.json.gz", "signs.safetensors", "transitions.npz")]
    fact_files = [FACT/"facts.json.gz", FACT/"fit.json"]
    shared = [Path("ilm/__init__.py"), Path("ilm/oracle_account_reader.py")]
    extra = [Path("ilm/hyz_factual_reader.py"), Path("scripts/read_hyz_fact.py")]
    libraries = ["numpy", "Pillow", "scipy", "torch", "safetensors"]
    footprint = dict(
        sign_model=logical_bytes(sign_files), additional_fact_model=logical_bytes(fact_files),
        sign_algorithm=logical_bytes([*shared, Path("scripts/read_oracle_account.py")]),
        full_fact_algorithm=logical_bytes([*shared, *extra]),
        additional_fact_algorithm=logical_bytes(extra),
        sign_dependencies=packages(libraries), fact_dependencies=packages(libraries+["rapidfuzz"]),
    )
    receipt = dict(verification="two first held source rows and first numeric aligned factual account",
                   cpu=sorted(os.sched_getaffinity(0)), python=platform.python_version(), platform=platform.platform(),
                   numpy=np.__version__, torch=str(torch.__version__), effective_torch_threads=torch.get_num_threads(),
                   visible_gpu_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                   verifier_sha256=data.hash_file(Path(__file__)), bindings=bindings, footprint=footprint,
                   sign=sign_results, fact=dict(first_id=address, account=first["account"], tier=first["tier"],
                   accounts=len(ids), pieces=len({r["piece"] for r in rows}), checks=fact_results),
                   timing=timing)
    path = out / RESULT
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    print(path, data.hash_file(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())
