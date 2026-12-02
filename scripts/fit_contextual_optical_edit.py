"""Fit the two registered optical gates using only the archived ASSET training PNGs."""

import os
if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.sparse import save_npz
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from ilm.visual_lm.contextual_rewrite import ContextualRewrite, features, matches, phrase_key, sparse_rows
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.optical_rewrite import OpticalRewrite, optical_words
from scripts.natural_reason_data import ROOT, runs

PARENT = ROOT / "artifacts/grounded_optical_rewrite"
EVIDENCE = ROOT / "references/evidence/grounded_optical_rewrite"
RULES = ROOT / "models/grounded_optical_rewrite/rules.zip"
MODEL = ROOT / "models/contextual_optical_edit"
FIT = ROOT / "references/evidence/contextual_optical_edit/fit.json"
PRIVATE = ROOT / "artifacts/contextual_optical_edit/training"
PROTOCOL = ROOT / "references/contextual_optical_edit_protocol.md"
PARENT_FIT = "4136412d76e2e8ec572d66c8547b59450de243323bbfc019a76b033b051d1505"
STATES = ("selected", "kept", "censored")


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def store(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def inputs():
    receipt = read(EVIDENCE / "fit.json")
    assert digest(EVIDENCE / "fit.json") == PARENT_FIT
    expected = {RULES: receipt["rules"], PARENT / "split.json": receipt["split"]}
    for name in ("training.zip", "training_pixels.json"):
        expected[PARENT / name] = receipt["private"][name]
    for path, checksum in expected.items():
        if digest(path) != checksum:
            raise ValueError(f"Frozen input hash mismatch: {path.name}")
    split = read(PARENT / "split.json")
    training = [(g, i) for g in split["training"] for i in split["row_indices"][g]]
    groups, indices = zip(*training, strict=True)
    assert len(set(groups)) == len(set(indices)) == len(training) == receipt["training_groups"] == 1600
    assert list(groups) == sorted(groups)
    hashes = read(PARENT / "training_pixels.json")
    names = {f"{i}/{part}.png" for i in indices for part in ("source", *(f"ref-{j}" for j in range(10)))}
    assert set(hashes) == names and len(names) == receipt["training_pngs"] == 17600
    return training, hashes, expected


def read_png(archive, name, hashes):
    blob = archive.read(name)
    if sha256(blob).hexdigest() != hashes[name]:
        raise ValueError(f"PNG digest mismatch: {name}")
    with Image.open(BytesIO(blob)) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError(f"Unexpected image encoding: {name}")
        return image.copy()


def same_raster(a, b):
    return a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()


def label(start, phrase, replacement, target, alignment):
    end = start + len(phrase)
    for tag, a, b, c, d in alignment:
        if tag == "equal" and a <= start and end <= b:
            return "kept"
        if tag == "replace" and (a, b) == (start, end) and tuple(target[c:d]) == replacement:
            return "selected"
    return "censored"


def collect(training, hashes, editor):
    records, counts, selected_groups = [], defaultdict(Counter), defaultdict(set)
    feature_rows = {arm: [] for arm in ("rule", "context")}
    aligned = 0
    with ZipFile(PARENT / "training.zip") as archive:
        assert set(archive.namelist()) == set(hashes) and len(archive.namelist()) == len(hashes)
        for group, index in training:
            def words_for(name):
                image = read_png(archive, f"{index}/{name}.png", hashes)
                words = optical_words(image)
                if not same_raster(picture(words), image):
                    raise ValueError(f"Non-reversible optical segmentation: {index}/{name}")
                return words

            src = words_for("source")
            all_matches = list(matches(src, editor.rules, scannable=False))
            scheduled = set(matches(src, editor.rules, scannable=True))
            _, always = editor.rewrite(picture(src))
            assert sorted((i, len(p), len(editor.rules[p])) for i, p in scheduled) == always
            labels = [[] for _ in all_matches]
            for j in range(10):
                target = words_for(f"ref-{j}")
                ops = SequenceMatcher(None, src, target, autojunk=False).get_opcodes()
                aligned += 1
                for k, (i, phrase) in enumerate(all_matches):
                    status = label(i, phrase, editor.rules[phrase], target, ops)
                    labels[k].append(status)
                    counts[phrase][status] += 1
                    if status == "selected":
                        selected_groups[phrase].add(group)
            for (i, p), responses in zip(all_matches, labels, strict=True):
                records.append(dict(group=group, index=index, start=i, width=len(p),
                                    phrase_id=phrase_key(p), scannable=(i, p) in scheduled, labels=responses))
                for arm in feature_rows:
                    feature_rows[arm].append(features(arm, src, i, p))
    assert aligned == 16000 and len(counts) == len(editor.rules) == 45
    # Reconcile the newly recovered optical labels with the independent, training-only recount.
    previous = read(EVIDENCE / "vote_denominators.json")
    assert previous["fit"] == PARENT_FIT and len(previous["rules"]) == len(counts)
    seen = set()
    for row in previous["rules"]:
        key = tuple(runs(row["source"]))
        assert key not in seen and tuple(runs(row["output"])) == editor.rules[key]
        seen.add(key)
        c = counts[key]
        assert (c["selected"], c["kept"], c["censored"], c.total()) == (
            row["selected"], row["kept"], row["other"], row["opportunities"])
    with ZipFile(RULES) as z:
        frozen = {".".join(r["source"]): set(r["groups"]) for r in json.loads(z.read("rules.json"))}
    assert frozen == {phrase_key(p): gs for p, gs in selected_groups.items()}
    return records, feature_rows


def fit_arm(tmp, arm, rows, records, positives, negatives, scan):
    started = time.monotonic()
    labeled = (positives + negatives) > 0
    names = sorted({f for row, yes in zip(rows, labeled, strict=True) if yes for f in row})
    matrix = sparse_rows(rows, {f: i for i, f in enumerate(names)})
    # Integer sample weights are the multiplicities of the individual human decisions.
    yes, no = np.flatnonzero(positives), np.flatnonzero(negatives)
    indices = np.r_[yes, no]
    y = np.r_[np.ones(len(yes), dtype=int), np.zeros(len(no), dtype=int)]
    weights = np.r_[positives[yes], negatives[no]]
    net = LogisticRegression(C=1., penalty="l2", solver="lbfgs", tol=1e-10, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        net.fit(matrix[indices], y, sample_weight=weights)
    assert net.classes_.tolist() == [0, 1]
    logits = net.decision_function(matrix)
    threshold = float(np.median(logits[scan]))
    accepted = logits >= threshold
    np.savez_compressed(tmp / f"{arm}.npz", schema=1, arm=arm, rules_sha256=digest(RULES),
                        features=names, coef=net.coef_[0], intercept=net.intercept_[0],
                        threshold=threshold)
    restored = ContextualRewrite(RULES, tmp, arm)
    assert np.array_equal(restored.score(rows), logits) and restored.threshold == threshold
    save_npz(tmp / f"{arm}_matrix.npz", matrix)
    for r, value, accept in zip(records, logits, accepted, strict=True):
        r[arm] = dict(logit=float(value), apply=bool(accept))
    train = logits[scan]
    per_rule = defaultdict(set)
    for r in records:
        if r["scannable"]:
            per_rule[r["phrase_id"]].add(r[arm]["apply"])
    mixed = sum(len(decisions) > 1 for decisions in per_rule.values())
    if arm == "rule":
        assert len(names) == len(per_rule) and mixed == 0
    return dict(features=len(names), nonzero_indicators=int(matrix.nnz), threshold=threshold,
                below=int((train < threshold).sum()), tied=int((train == threshold).sum()),
                above=int((train > threshold).sum()), edits_retained=int(accepted[scan].sum()),
                retained_fraction=float(accepted[scan].mean()), rules_with_both_decisions=mixed,
                iterations=int(net.n_iter_[0]),
                seconds=time.monotonic()-started, weights=digest(tmp / f"{arm}.npz"))


def feature_checks(editor):
    # Use only training-rule ink. Moving an out-of-window word must leave the context unchanged.
    phrase = next(iter(editor.rules))
    words = list(dict.fromkeys(w for p in editor.rules for w in p))
    a, b, c, d, e, f = words[:6]
    seq = [a, b, c, *phrase, d, e, f]
    base = features("context", seq, 3, phrase)
    rule = features("rule", seq, 3, phrase)
    assert rule == ["r=" + phrase_key(phrase)]
    assert len(base) == len(set(base)) == 25
    for index in (1, 2, 3 + len(phrase), 4 + len(phrase)):
        changed = seq.copy()
        changed[index] = f
        assert features("rule", changed, 3, phrase) == rule
        assert features("context", changed, 3, phrase) != base
    for index in (0, len(seq)-1):
        changed = seq.copy()
        changed[index] = c
        assert features("context", changed, 3, phrase) == base
    edges = features("context", phrase, 0, phrase)
    assert {n for n in edges if not n.startswith("r=")} == {
        "L1:edge=BOS", "L2:edge=BOS", "R1:edge=EOS", "R2:edge=EOS"}
    for slot in ("L1", "L2", "R1", "R2"):
        for kind in ("word", "first", "last"):
            tag, = [s for s in base if s.startswith(f"{slot}:{kind}=")]
            assert rule[0] + "|" + tag in base
    # Nested and adjacent candidates keep their old schedule even when a gate rejects a match.
    choices = {(a, b): (d,), (a,): (c,), (b,): (e,), (c,): (f,)}
    assert list(matches([a,b,c], choices, scannable=True)) == [(0,(a,b)), (2,(c,))]
    assert len(list(matches([a,b,c], choices, scannable=False))) == 4


def verify_restore(tmp, training, hashes, records, editor):
    gates = {arm: ContextualRewrite(RULES, tmp, arm) for arm in ("rule", "context")}
    by_source = defaultdict(list)
    for r in records:
        if r["scannable"]:
            by_source[r["index"]].append(r)
    feature_checks(editor)
    with ZipFile(PARENT / "training.zip") as z:
        for _, index in training:
            image = read_png(z, f"{index}/source.png", hashes)
            src = optical_words(image)
            for arm, gate in gates.items():
                expected, edits, cursor = [], [], 0
                for row in by_source[index]:
                    i, n = row["start"], row["width"]
                    phrase = tuple(src[i:i+n])
                    assert phrase_key(phrase) == row["phrase_id"]
                    if row[arm]["apply"]:
                        expected.extend(src[cursor:i])
                        expected.extend(editor.rules[phrase])
                        edits.append((i, n, len(editor.rules[phrase])))
                        cursor = i + n
                expected.extend(src[cursor:])
                actual, events = gate.rewrite(image)
                assert events == edits and same_raster(actual, picture(expected) if edits else image)
    return len(training) * len(gates)


def run(tmp):
    start = time.monotonic()
    training, hashes, bound = inputs()
    editor = OpticalRewrite(RULES)
    records, feature_rows = collect(training, hashes, editor)
    tally = Counter(s for r in records for s in r["labels"])
    scan = np.array([r["scannable"] for r in records])
    positives = np.array([r["labels"].count("selected") for r in records])
    negatives = np.array([r["labels"].count("kept") for r in records])
    assert set(tally) == set(STATES) and tally.total() == 10 * len(records)
    print(f"Verified all 17,600 training PNGs; {len(records)} occurrences, {scan.sum()} scannable.", flush=True)
    arms = {arm: fit_arm(tmp, arm, rows, records, positives, negatives, scan)
            for arm, rows in feature_rows.items()}
    trials = verify_restore(tmp, training, hashes, records, editor)
    for arm, result in arms.items():
        assert result["above"] + result["tied"] == result["edits_retained"]
        assert result["above"] + result["tied"] + result["below"] == int(scan.sum())
    with (tmp / "opportunities.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    private = {name: digest(tmp / name) for name in
               ("opportunities.jsonl", "rule_matrix.npz", "context_matrix.npz")}
    paths = [PROTOCOL, Path(__file__).resolve(), EVIDENCE / "fit.json", EVIDENCE / "vote_denominators.json",
             ROOT / "ilm/visual_lm/contextual_rewrite.py", ROOT / "ilm/visual_lm/optical_rewrite.py",
             ROOT / "ilm/visual_lm/natural_reason.py"]
    bound.update({p: digest(p) for p in paths})
    store(tmp / "fit.json", dict(training_groups=len(training), training_pages=len(training),
          reference_alignments=16000, verified_pngs=len(hashes), rules=len(editor.rules),
          groups_with_opportunities=len({r["group"] for r in records}), occurrences=len(records),
          scannable_opportunities=int(scan.sum()), class_counts=tally, fitted_labels=int((positives+negatives).sum()),
          completely_censored_occurrences=int(np.count_nonzero((positives+negatives)==0)),
          scannable_class_counts=dict(Counter(s for r in records if r["scannable"] for s in r["labels"])),
          fit="Binary sparse indicators, unscaled. Unpenalized intercept; L2 logistic regression, C=1, lbfgs. Each selected/kept reference has unit weight.",
          calibration="Median apply logit across all scannable training occurrences, once per occurrence. Apply at or above threshold, including ties.",
          arms=arms, restore_checks=dict(png_arm_decisions=trials, batch_logits_exact=True,
          rule_only_context_invariance=True, four_optical_neighbors=True, boundary_glyphs=True,
          source_edges=True, rule_interactions=True, nested_scan=True, forty_five_rule_recounts=True,
          supporting_group_sets_match=True),
          private_training={str((PRIVATE / name).relative_to(ROOT)): h for name,h in private.items()},
          bindings={str(p.relative_to(ROOT)): h for p,h in bound.items()},
          sklearn=sklearn.__version__, max_cpu_threads=2, elapsed_seconds=time.monotonic()-start))
    # The receipt is the completion marker. All models and private data are closed and verified first.
    for name in private:
        (tmp / name).replace(PRIVATE / name)
    for arm in arms:
        (tmp / f"{arm}.npz").replace(MODEL / f"{arm}.npz")
    (tmp / "fit.json").replace(FIT)
    print(json.dumps(dict(classes=tally, arms=arms, restored_page_arms=trials), indent=2), flush=True)


if __name__ == "__main__":
    for path in (PRIVATE, MODEL, FIT.parent):
        path.mkdir(parents=True, exist_ok=True)
    lock = os.open(PRIVATE, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if FIT.exists():
            raise FileExistsError("The fit receipt already exists")
        with TemporaryDirectory(dir=PRIVATE) as temp, threadpool_limits(limits=2):
            run(Path(temp))
    finally:
        os.close(lock)
