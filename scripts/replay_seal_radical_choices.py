"""Replay supplied-clause assignments using the full distribution and public attachments."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from ilm.seal_radical_writer import Writer


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path("references/evidence")
CHOICE = EVIDENCE / "seal_radical_choice"
NATIVE = EVIDENCE / "seal_radical_reading"
LABELS = EVIDENCE / "seal_radical_assessment"
OUTPUT = EVIDENCE / "seal_radical_choice_replay"
PUBLISHER = Path("artifacts/shuowen_codh_source/TE00039.zip")
PUBLISHER_SHA = "d6226629d7b46613a0838a1c4b9866767433012bb01080d16d2e915c851e0ede"
CHOICE_SHA = "fbf30c28bb76c268b3adda5f0614434c80555367e1ddb4174dbab9afac8497d8"
NATIVE_SHA = "f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c"
LABEL_SHA = "53bec1f6d550c02572a0e87fc5152b3a964317b91e8163066b214ef179eb7b1d"
PROTOCOL = Path("references/seal_radical_choice_protocol.md")
ARMS = ("radical", "direct", "nearest", "prior")
NAMES = {1: "first image with first wording", -1: "first image with second wording", 0: "tie"}


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def check_file(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        actual = digest.hexdigest()
    require(actual == expected, path)
    return actual


def authenticated(directory, filename, expected):
    check_file(directory / filename, expected)
    receipt = json.loads((directory / filename).read_bytes())
    for name, digest in receipt.get("files", {}).items():
        check_file(directory / name, digest)
    for name, digest in receipt.get("bindings", {}).items():
        check_file(Path(name), digest)
    return receipt


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def compare(observed, expected, location, diffs):
    if isinstance(observed, dict):
        require(observed.keys() == expected.keys(), location)
        for key, val in observed.items():
            compare(val, expected[key], location + "/" + key, diffs)
    elif isinstance(observed, list):
        require(len(observed) == len(expected), location)
        for val, ref in zip(observed, expected, strict=True):
            compare(val, ref, location, diffs)
    elif isinstance(observed, float):
        require(math.isclose(observed, expected, abs_tol=0, rel_tol=1e-12), (location, observed, expected))
        diffs.append(abs(observed - expected))
    else:
        require(observed == expected, (location, observed, expected))


def masses(split, writer, attached):
    rows = list(records(NATIVE / f"{split}.emissions.jsonl.gz"))
    require(len(set(r["group"] for r in rows)) == len(rows), "repeated source family")
    words = sorted({attached[r["id"]]["opening"] for r in rows})
    slots = {word: i for i, word in enumerate(words)}
    indices = [writer.index.get(word, -1) for word in words]
    present = np.array(indices) >= 0
    columns = np.array(indices)[present]
    max_norm_error = 0.
    for r in rows:
        gold = attached[r["id"]]
        require(all(gold[k] == r[k] for k in ("split", "source", "group")), r["id"])
        law = writer.distribution(r["q"])
        max_norm_error = max(max_norm_error, abs(float(law.sum()) - 1))
        require(np.isfinite(law).all() and law.min() >= 0 and max_norm_error < 1e-10, r["id"])
        projected = np.zeros(len(words))
        projected[present] = law[columns]
        neighbors = r["neighbors"]
        require(len(neighbors) == 32, r["id"])
        direct = Counter()
        for n in neighbors:
            direct[writer.training[n["id"]]] += n["weight"]
        require(abs(sum(direct.values()) - 1) < 1e-10, r["id"])
        nearest = writer.training[neighbors[0]["id"]]
        require(nearest == r["arms"]["nearest"]["gloss"], r["id"])
        g = gold["opening"]
        r.update(gold=gold, word=g, supported=bool(projected[slots[g]] > 0),
                 radical=projected, direct=direct, nearest=nearest)
    return rows, slots, max_norm_error


def pair_record(rows, slots, prior, selection):
    words = [r["word"] for r in rows]
    gold = [r["gold"] for r in rows]
    matrices = {
        "radical": [[float(r["radical"][slots[w]]) for w in words] for r in rows],
        "direct": [[r["direct"][w] for w in words] for r in rows],
        "nearest": [[int(r["nearest"] == w) for w in words] for r in rows],
        "prior": [[prior.get(w, 0.) for w in words] for _ in rows],
    }
    arms = {}
    for name, matrix in matrices.items():
        left, right = matrix
        x, y = left[0] * right[1], left[1] * right[0]
        decision = 0 if math.isclose(x, y, rel_tol=1e-12, abs_tol=0) else (1 if x > y else -1)
        arms[name] = dict(matrix=matrix, intact=x, exchanged=y, decision=decision,
                          intact_fraction=x / (x + y) if x + y else None)
    return dict(split=rows[0]["split"], selection=selection, ids=[r["id"] for r in rows],
                sources=[r["source"] for r in rows], heads=[g["head"] for g in gold], glosses=words,
                same_radical=gold[0]["gold_radical"] == gold[1]["gold_radical"],
                identical=words[0] == words[1], contains_unseen=any(w not in prior for w in words),
                both_supported=all(r["supported"] for r in rows), arms=arms)


def bootstrap(pairs):
    n = len(pairs)
    draws = np.random.Generator(np.random.PCG64(20261220)).integers(n, size=(10000, n)) if n else None
    summary = {}
    for name in ARMS:
        decisions = [p["arms"][name]["decision"] for p in pairs]
        counts = Counter(decisions)
        result = dict(correct=counts[1], tied=counts[0], wrong=counts[-1], fraction=None)
        if n:
            points = (np.asarray(decisions) + 1.) / 2
            result["fraction"] = float(np.mean(points))
            result["interval"] = np.quantile(points[draws].mean(axis=1), [.025, .975]).tolist()
        summary[name] = result
    return summary


def example_command(spec, directory):
    command = [sys.executable, "-m", "scripts.choose_seal_meaning"]
    with ZipFile(spec["native_archive"]) as archive:
        for i, digest in enumerate(spec["sources"]):
            jpeg = archive.read(digest + ".jpg")
            require(hashlib.sha256(jpeg).hexdigest() == digest, digest)
            path = directory / f"image-{i+1}.jpg"
            path.write_bytes(jpeg)
            command.append(str(path))
    for gloss in spec["glosses"]:
        command.extend(["--gloss", gloss])
    return command


def run_example(spec):
    with tempfile.TemporaryDirectory() as tmp:
        command = example_command(spec, Path(tmp))
        return subprocess.check_output(command, cwd=ROOT)


def replay_example(pair, where, attached, root, publisher):
    spec = {k: pair[k] for k in ("split", "heads", "ids", "sources", "glosses", "selection")}
    spec.update(native_archive=str(NATIVE / (pair["split"] + ".pixels.zip")),
                xu_ids=[attached[i]["xu_id"] for i in spec["ids"]],
                publisher_archive="https://codh.rois.ac.jp/tensho/dataset/v2/TE00039.zip",
                publisher_members=spec["ids"], command=["python", "-m", "scripts.choose_seal_meaning",
                    "image-1.jpg", "image-2.jpg", "--gloss", spec["glosses"][0], "--gloss", spec["glosses"][1]])
    for member, sha in zip(spec["ids"], spec["sources"], strict=True):
        require(hashlib.sha256(publisher.read(member)).hexdigest() == sha, member)
    raw = run_example(spec)
    answer = pair["arms"]["radical"]
    expected = dict(assignment=NAMES[answer["decision"]], glosses=spec["glosses"],
                    probabilities=answer["matrix"], intact_fraction=answer["intact_fraction"])
    diff = []
    compare(json.loads(raw), expected, where, diff)
    write(root / where / "request.json", spec)
    (root / where / "stdout.json").write_bytes(raw)
    return dict(decision=answer["decision"], max_absolute_difference=max(diff),
                stdout_sha256=hashlib.sha256(raw).hexdigest(), ids=spec["ids"])


def audit(root):
    started = time.perf_counter()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    limits = {k: (cg / k).read_text().strip() for k in ("cpu.max", "memory.max", "memory.swap.max")}
    require(len(os.sched_getaffinity(0)) == 1 and int(limits["memory.max"]) <= 2**31
            and limits["memory.swap.max"] == "0", limits)
    original = authenticated(CHOICE, "result.json", CHOICE_SHA)
    protocol = subprocess.check_output(["git", "show", "2c831f01:" + str(PROTOCOL)])
    require(hashlib.sha256(protocol).hexdigest() == original["bindings"][str(PROTOCOL)], "protocol")
    seal = authenticated(NATIVE, "freeze.json", NATIVE_SHA)
    annotations = authenticated(LABELS, "numerical.json", LABEL_SHA)
    check_file(LABELS / "exact.jsonl.gz", annotations["exact"])
    require(annotations["native"] == original["native"] == NATIVE_SHA, "native seal")
    check_file(PUBLISHER, PUBLISHER_SHA)
    attached = {r["id"]: r for r in records(LABELS / "exact.jsonl.gz")}
    writer = Writer.load()
    require(list(writer.radicals) == seal["radicals"], "radical order")
    prior_counts = Counter(writer.training.values())
    prior = {word: count / len(writer.training) for word, count in prior_counts.items()}
    known_pairs = iter(records(CHOICE / "pairs.jsonl.gz"))
    results, examples, dropped, norm = {}, {}, {}, {}
    pair_error = interval_error = 0.
    total = 0
    seen = set()
    with ZipFile(PUBLISHER) as publisher:
        for split in ("dev", "test"):
            rows, slots, norm[split] = masses(split, writer, attached)
            ordered = sorted(rows, key=lambda r: hashlib.sha256(
                f"shuowen-radical-pair-v1|{split}|{r['id']}".encode()).digest())
            for r in ordered:
                require(r["id"] not in seen, r["id"])
                seen.add(r["id"])
            results[split], dropped[split] = {}, {}
            for selection in ("all", "support_conditioned"):
                pool = [r for r in ordered if selection == "all" or r["supported"]]
                dropped[split][selection] = pool[-1]["id"] if len(pool) % 2 else None
                pairs = []
                for first in range(0, len(pool) - 1, 2):
                    pair = pair_record(pool[first:first+2], slots, prior, selection)
                    diff = []
                    compare(pair, next(known_pairs), "/".join([split, selection, str(first)]), diff)
                    pair_error = max(pair_error, max(diff))
                    pairs.append(pair)
                total += len(pairs)
                strata = dict(all=pairs, both_supported=[p for p in pairs if p["both_supported"]],
                              same_radical=[p for p in pairs if p["same_radical"]],
                              different_radicals=[p for p in pairs if not p["same_radical"]],
                              includes_unseen=[p for p in pairs if p["contains_unseen"]])
                summary = dict(sources=len(pool), pairs=len(pairs), identical=sum(p["identical"] for p in pairs),
                               strata={key: bootstrap(group) for key, group in strata.items()})
                diff = []
                compare(summary, original["splits"][split][selection], split + "/" + selection, diff)
                interval_error = max(interval_error, max(diff))
                results[split][selection] = summary
                if selection == "all":
                    for criterion, decision in (("first_supported_correct", 1), ("first_supported_wrong", -1)):
                        pair = next(p for p in strata["both_supported"] if p["arms"]["radical"]["decision"] == decision)
                        where = split + "/" + criterion
                        examples[where] = replay_example(pair, where, attached, root, publisher)
    require(seen == set(attached) and next(known_pairs, None) is None, "unmatched rows/pairs")
    passed = all(s["all"]["strata"]["all"]["radical"]["interval"][0] > .5 for s in results.values())
    require(passed == original["pass_both"], "decision")
    artifacts = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob("*.json"))}
    return dict(protocol_commit="2c831f01", protocol_sha256=original["bindings"][str(PROTOCOL)],
                choice_sha256=CHOICE_SHA, native_sha256=NATIVE_SHA, numerical_sha256=LABEL_SHA,
                public_attachments_sha256=annotations["exact"], publisher_archive_sha256=PUBLISHER_SHA,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                rows=len(seen), pairs_including_support_conditioned_roster=total, splits=results, odd_source_dropped=dropped,
                pass_both=passed, max_pair_absolute_error=pair_error, max_summary_absolute_error=interval_error,
                max_normalization_error=norm, examples=examples, files=artifacts,
                seconds=time.perf_counter()-started, limits=limits, cpu=sorted(os.sched_getaffinity(0)),
                cgroup_memory_peak_bytes=int((cg/"memory.peak").read_text()),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=[f"{s}/first_supported_{outcome}" for s in ("dev", "test")
                                              for outcome in ("correct", "wrong")])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.example:
        spec = json.loads((args.output / args.example / "request.json").read_bytes())
        sys.stdout.buffer.write(run_example(spec))
        return
    if (args.output / "receipt.json").exists():
        raise FileExistsError(args.output / "receipt.json")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "replay"
        root.mkdir()
        receipt = audit(root)
        write(root / "receipt.json", receipt)
        root.rename(args.output)
    print("Authenticated", receipt["rows"], "sources and", len(receipt["examples"]), "paired CLI outputs.")


if __name__ == "__main__":
    main()
