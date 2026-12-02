"""Fit once on training triples, evaluate the frozen model and publish counts and public examples."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import signal
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(ROOT))
WORK = ROOT / "artifacts/optical_word_derivation"
PUBLIC = ROOT / "references/evidence/optical_word_derivation"
CORPUS = ROOT / "artifacts/word_graph_v1/corpus.json"
HASH = "4eb88f23769c3bca470027dc6bf55525d8e7bae785a80a7257b845d7134936ba"
PROTOCOL = ROOT / "references/optical_word_derivation_protocol.md"
PROTOCOL_HASH = "91c1ecaad934c502a2e59197d2eae791bb96742910ead586853059088d2df72d"
RELS = ("base", "prefix", "suffix", "root", "ancestor", "next")
ARMS = ("identity", "frequency", "nearest", "program")
CELL = 32**2


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=None)
def glyph(ch):
    from scripts.etym.dictionary_stream import tile

    return tile(ch).tobytes()


@lru_cache(maxsize=None)
def ink(text):
    return tuple(map(glyph, text))


@lru_cache(maxsize=None)
def form_problem(text):
    if not text or text.startswith("@ink/"):
        return "empty_or_nonlexical"
    if any(c.isspace() for c in text):
        return "multiple_or_spaced_words"
    if len(text) > 32:
        return "over_32_cells"
    if bytes(CELL) in ink(text):
        return "invisible_cell"
    return ""


def exclusion(row):
    if row["rel"] not in RELS:
        return "other_relation"
    for field in ("head", "target"):
        problem = form_problem(row[field])
        if problem:
            return field + "_" + problem
    return "eligible"


def optid(word):
    return sha(b"".join(word))


def prepare_fit(rows, keys, bindings):
    from ilm.visual_lm.word_derivation import WordDerivation

    receipt = WORK / "fit.json"
    weights = WORK / "weights.json.gz"
    if receipt.exists():
        rec = load(receipt)
        check(
            rec["bindings"] == bindings and sha(weights.read_bytes()) == rec["weights"],
            "Changed fit bindings",
        )
        return rec
    t = time.monotonic()
    cpu = time.process_time()
    model = WordDerivation()
    seen = Counter()
    no_alignment = Counter()
    for r in rows:
        if r["split"] != "train" or exclusion(r) != "eligible":
            continue
        rel = r["rel"]
        seen[rel] += 1
        if not model.observe(keys[rel], ink(r["head"]), ink(r["target"])):
            no_alignment[rel] += 1
    check(set(seen) == set(RELS), "A relation has no training examples")
    model.index()
    with TemporaryDirectory(dir=WORK) as td:
        temp = Path(td)
        model.save(temp / "weights.json.gz")
        rec = dict(
            bindings=bindings,
            weights=sha((temp / "weights.json.gz").read_bytes()),
            weight_bytes=(temp / "weights.json.gz").stat().st_size,
            fit_seconds=time.monotonic() - t,
            fit_cpu_seconds=time.process_time() - cpu,
            train_rows=dict(seen),
            no_shared_glyph={r: no_alignment[r] for r in RELS},
            programs={
                r: len(model.relations[k].counts.get(((), ()), {}))
                for r, k in keys.items()
            },
        )
        dump(temp / "fit.json", rec)
        if weights.exists():
            check(
                sha(weights.read_bytes()) == rec["weights"], "Unsealed weights differ"
            )
        (temp / "weights.json.gz").replace(weights)
        (temp / "fit.json").replace(receipt)
    return rec


def count_rows(rows):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["split"], r["src"], r["rel"]][exclusion(r)] += 1
    return [
        dict(
            split=k[0],
            source=k[1],
            relation=k[2],
            rows=sum(v.values()),
            outcomes=dict(v),
        )
        for k, v in sorted(counts.items())
    ]


def independent_novel(rows):
    """Rebuild the case partition from all eligible triples, using optical SHA256 IDs."""
    fitted = set()
    gold = defaultdict(set)
    for r in rows:
        if r["rel"] not in RELS or form_problem(r["head"]) or form_problem(r["target"]):
            continue
        target = optid(ink(r["target"]))
        if r["split"] == "train":
            fitted.add(target)
        else:
            gold[r["src"], r["head"], r["rel"]].add(target)
    return {
        k: (ts.isdisjoint(fitted) and optid(ink(k[1])) not in ts)
        for k, ts in gold.items()
    }


def score(group):
    return dict(
        cases=len(group), correct={a: sum(r["correct"][a] for r in group) for a in ARMS}
    )


def paired(group):
    result = {}
    for a in ARMS[:-1]:
        gained = sum(r["correct"]["program"] and not r["correct"][a] for r in group)
        lost = sum(r["correct"][a] and not r["correct"]["program"] for r in group)
        result[a] = dict(gained=gained, lost=lost, net=gained - lost)
    return result


class Pictures:
    def __init__(self, archive):
        self.archive = archive
        self.hashes = {}

    def add(self, word):
        from PIL import Image
        from ilm.visual_lm.word_derivation import picture, surface

        code = optid(word)
        if code not in self.hashes:
            data = BytesIO()
            picture(word).save(data, format="PNG", compress_level=3)
            with Image.open(BytesIO(data.getvalue())) as image:
                check(surface(image) == word, "Native strip failed exact readback")
            self.archive.writestr(code + ".png", data.getvalue())
            self.hashes[code] = sha(data.getvalue())
        return code


def evaluate(rows, keys, fit, stage):
    from ilm.visual_lm.word_derivation import WordDerivation, derive, picture, surface
    from scripts.etym.word_graph import norm

    t = time.monotonic()
    model = WordDerivation.load(WORK / "weights.json.gz")
    load_seconds = time.monotonic() - t
    key_images = {k: picture(v) for k, v in keys.items()}
    attested = defaultdict(dict)
    families = defaultdict(set)
    all_targets = set()
    train_heads = set()
    train_norms = set()
    train_families = set()
    private_words = set()
    public_words = set()
    public_programs = set()
    for r in rows:
        if exclusion(r) != "eligible":
            continue
        h, w = ink(r["head"]), ink(r["target"])
        if r["src"] == "wiktionary":
            public_words.update((h, w))
        else:
            private_words.update((h, w))
        if r["split"] == "train":
            all_targets.add(w)
            train_heads.add(h)
            train_norms.add(norm(r["head"]))
            train_families.add(r["group"])
            if r["src"] == "wiktionary":
                public_programs.update((r["rel"], p) for p in derive(h, w))
        else:
            case = r["src"], r["head"], r["rel"]
            attested[case][w] = None
            families[case].add(r["group"])

    independent = independent_novel(rows)
    check(set(attested) == set(independent), "Independent case partition differs")
    strict = []
    # Seal the target-independent predictions before any exact/novel scoring.
    # Only the pictured head and pictured key reach the deployed inference function.
    seconds = Counter()
    predicted = {}
    with ZipFile(stage / "surfaces.zip", "w") as archive:
        pics = Pictures(archive)
        for case in attested:
            _, h, rel = case
            head = ink(h)
            head_image = picture(head)
            pics.add(head)
            pics.add(keys[rel])
            outputs = {}
            for arm in ARMS:
                start = time.perf_counter()
                image = model.answer(head_image, key_images[rel], arm)
                seconds[arm] += time.perf_counter() - start
                out = surface(image)
                pics.add(out)
                outputs[arm] = out
            predicted[case] = outputs
        sealed = [
            dict(
                case=i,
                head=optid(ink(h)),
                key=optid(keys[rel]),
                outputs={a: optid(v) for a, v in predicted[c].items()},
            )
            for i, c in enumerate(attested)
            for _, h, rel in [c]
        ]
        dump(stage / "predictions.json", sealed)
        examples = {}
        grades = []
        for i, (case, answers) in enumerate(attested.items()):
            src, h, rel = case
            head = ink(h)
            unseen = all(w not in all_targets for w in answers)
            novel = unseen and all(w != head for w in answers)
            check(novel == independent[case], "Independent novel membership differs")
            out = predicted[case]
            correct = {a: w in answers for a, w in out.items()}
            record = dict(
                index=i,
                source=src,
                head=optid(head),
                key=optid(keys[rel]),
                relation=rel,
                targets=[pics.add(w) for w in answers],
                families=sorted(families[case]),
                predicted=sealed[i]["outputs"],
                correct=correct,
                novel=novel,
                all_targets_unseen=unseen,
            )
            grades.append(record)
            if novel:
                strict.append(record)
            label = (
                "novel_success"
                if novel and correct["program"]
                else "failure"
                if not correct["program"]
                else None
            )
            if src == "wiktionary" and label and label not in examples:
                choice, p = model.relations[keys[rel]].choose(head)
                check(choice == out["program"], "Example replay differs")
                # No private-only surface is released. A new synthesis must have
                # an independent public training witness for its exact program.
                share = choice in public_words or (
                    choice not in private_words and (rel, p) in public_programs
                )
                selected = {
                    "head": head,
                    "key": keys[rel],
                    **{f"target-{j}": w for j, w in enumerate(answers)},
                }
                if share:
                    selected["reply"] = choice
                examples[label] = dict(
                    index=i,
                    source=src,
                    relation=rel,
                    reply_releasable=share,
                    members={k: pics.add(w) for k, w in selected.items()},
                )
        dump(stage / "surface_hashes.json", pics.hashes)
    dump(stage / "grades.json", grades)
    dump(stage / "examples.json", examples)
    by_rel = {
        r: dict(
            all=score([g for g in grades if g["relation"] == r]),
            novel=score([g for g in strict if g["relation"] == r]),
        )
        for r in RELS
    }
    by_src = {}
    for src in sorted({c[0] for c in attested}):
        g = [x for x in grades if x["source"] == src]
        n = [x for x in g if x["novel"]]
        u = [x for x in g if x["all_targets_unseen"]]
        by_src[src] = dict(
            all=score(g),
            novel=score(n),
            novel_paired=paired(n),
            all_targets_unseen=score(u),
            unseen_paired=paired(u),
        )
    all_scores, novel_scores = score(grades), score(strict)
    sources_ten = [
        s
        for s, v in by_src.items()
        if min(x["net"] for x in v["novel_paired"].values()) >= 10
    ]
    thresholds = dict(
        at_least_20_novel=novel_scores["correct"]["program"] >= 20,
        strict_pooled_gain=all(
            all_scores["correct"]["program"] > all_scores["correct"][a]
            for a in ARMS[:-1]
        ),
        ten_additional_in_one_source=bool(sources_ten),
    )
    test_heads = {ink(h) for _, h, _ in attested}
    test_norms = {norm(h) for _, h, _ in attested}
    test_families = set().union(*families.values())
    overlap = dict(
        train_optical_heads=len(train_heads),
        dev_optical_heads=len(test_heads),
        optical_heads_in_both=len(train_heads & test_heads),
        normalized_heads_in_both=len(train_norms & test_norms),
        train_families=len(train_families),
        dev_families=len(test_families),
        families_in_both=len(train_families & test_families),
    )
    return dict(
        fit=fit,
        rows=count_rows(rows),
        pooled=all_scores,
        strict_novel=novel_scores,
        pooled_paired=paired(grades),
        by_relation=by_rel,
        by_source=by_src,
        independent_novel_cases=sum(independent.values()),
        multi_target_cases=sum(len(ts) > 1 for ts in attested.values()),
        mixed_seen_unseen_cases=sum(
            any(w in all_targets for w in ts) and any(w not in all_targets for w in ts)
            for ts in attested.values()
        ),
        overlap=overlap,
        thresholds=thresholds,
        qualifies=all(thresholds.values()),
        ten_gain_sources=sources_ten,
        inference_seconds=seconds,
        mean_ms_per_case={a: 1000 * s / len(grades) for a, s in seconds.items()},
        load_and_index_seconds=load_seconds,
        native_png_surfaces=len(pics.hashes),
        selection="First public case in corpus order satisfying each criterion. Expected surfaces are public Wiktionary. A private-only prediction is withheld.",
        attribution="Wiktionary contributors via Wiktextract and Kaikki, CC BY-SA 4.0 (public examples).",
        novelty="Every admissible target differs optically from the head and is absent from the union of all fitting targets for all six relations.",
    )


def run():
    from scripts.etym.word_graph import PROMPTS

    raw = CORPUS.read_bytes()
    check(
        sha(raw) == HASH and sha(PROTOCOL.read_bytes()) == PROTOCOL_HASH,
        "Registration or corpus mismatch",
    )
    rows = json.loads(raw)["triples"]
    check(
        {r["split"] for r in rows} == {"train", "development"},
        "Unexpected graph partition",
    )
    keys = {rel: ink(PROMPTS[rel][0]) for rel in RELS}
    check(len(set(keys.values())) == 6, "Relation-key collision")
    bindings = dict(
        corpus=HASH,
        protocol=PROTOCOL_HASH,
        trainer=sha(Path(__file__).read_bytes()),
        model=sha((ROOT / "ilm/visual_lm/word_derivation.py").read_bytes()),
        canonical_keys={r: optid(k) for r, k in keys.items()},
    )
    fit = prepare_fit(rows, keys, bindings)
    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td)
        result = evaluate(rows, keys, fit, stage)
        files = (
            "predictions.json",
            "grades.json",
            "examples.json",
            "surfaces.zip",
            "surface_hashes.json",
        )
        result["private_sha256"] = {n: sha((stage / n).read_bytes()) for n in files}
        PUBLIC.mkdir(parents=True, exist_ok=True)
        PUBLIC.chmod(0o755)
        with TemporaryDirectory(dir=PUBLIC) as td2:
            public = Path(td2)
            selections = load(stage / "examples.json")
            hashes = load(stage / "surface_hashes.json")
            with ZipFile(stage / "surfaces.zip") as z:
                for name, entry in selections.items():
                    folder = public / name
                    folder.mkdir()
                    for label, code in entry["members"].items():
                        png = z.read(code + ".png")
                        check(sha(png) == hashes[code], "Original example PNG mismatch")
                        (folder / (label + ".png")).write_bytes(png)
                    entry["png_sha256"] = {
                        label: hashes[code] for label, code in entry["members"].items()
                    }
            result.update(
                examples=selections,
                seconds=time.monotonic() - START,
                cpu_seconds=time.process_time() - CPU_START,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                nice=os.getpriority(os.PRIO_PROCESS, 0),
            )
            dump(public / "result.json", result)
            for n in files:
                (stage / n).replace(WORK / n)
            for name in selections:
                dest = PUBLIC / name
                dest.mkdir(exist_ok=True)
                dest.chmod(0o755)
                for f in (public / name).iterdir():
                    f.chmod(0o644)
                    f.replace(dest / f.name)
            (public / "result.json").chmod(0o644)
            (public / "result.json").replace(PUBLIC / "result.json")
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (PUBLIC / "result.json").exists():
            raise FileExistsError("Sealed result already exists")

        def timeout(*_):
            raise TimeoutError("Registered ten-minute ceiling reached")

        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(600)
        try:
            r = run()
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in ("pooled", "strict_novel", "thresholds", "seconds")
                    },
                    indent=2,
                )
            )
        finally:
            signal.alarm(0)


if __name__ == "__main__":
    START = time.monotonic()
    CPU_START = time.process_time()
    main()
