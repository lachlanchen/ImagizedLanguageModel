"""Post-assessment distance ceilings for the 661 previously scored unseen spellings."""

from collections import Counter, defaultdict
import gzip
import json
from zipfile import ZipFile

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
EVIDENCE = ROOT / "references/evidence"
ASSESS = EVIDENCE / "tla_dictionary_reading_assessment"
RELEASE = EVIDENCE / "tla_dictionary_reading"
OUT = EVIDENCE / "tla_dictionary_ceiling"
MODEL = ROOT / "models/tla_dictionary_reader"
FIT = EVIDENCE / "tla_word_reading_data/fit.jsonl.gz"
PROTOCOL = ROOT / "references/tla_dictionary_ceiling_protocol.md"
RESULT_SHA = "def975b4c5315bd004ff4d0828e5c4bba36b1143c3be907cd79aee2975f059b1"
FREEZE_SHA = "0541feb26bf7d90ea571d95103905f966866c8d401efd13828a492ec2ba8bae9"
PROTOCOL_SHA = "33afed67336e5f3f5cd3ea609664c46320a4168596c9cb1814ef670fe230ab0d"
CATEGORIES = (
    "absent",
    "farther_gold",
    "equal_to_fit",
    "worse_than_fit",
    "ambiguous_closer",
    "unique_recovered",
)


def checked(path, expected):
    native.check(native.file_hash(path) == expected, "Changed input " + str(path))
    return json.loads(path.read_bytes())


def stores():
    assessed = checked(ASSESS / "result.json", RESULT_SHA)
    native.check(assessed["freeze_sha256"] == FREEZE_SHA, "Wrong retrospective ledger")
    release = checked(RELEASE / "freeze.json", FREEZE_SHA)
    for name in ("scores.jsonl.gz",):
        native.check(
            native.file_hash(ASSESS / name) == assessed["files"][name],
            "Joined ledger changed",
        )
    native.check(
        native.file_hash(RELEASE / "pixels.zip") == release["files"]["pixels.zip"],
        "Changed native pixels",
    )
    model = checked(
        MODEL / "fit.json", release["bindings"]["models/tla_dictionary_reader/fit.json"]
    )
    fit_model = checked(
        ROOT / "models/tla_open_spelling_reader/fit.json", model["baseline_sha256"]
    )
    native.check(
        native.file_hash(FIT) == fit_model["bindings"][str(FIT.relative_to(ROOT))],
        "FIT bank",
    )
    path = MODEL / "dictionary.json.gz"
    native.check(native.file_hash(path) == model["files"][path.name], "Dictionary")
    with gzip.open(path, "rb") as f:
        entries = json.load(f)
    by_form = defaultdict(list)
    for row in entries:
        by_form[tuple(row["keys"])].append(row["entry"])
    forms = sorted(by_form)
    ids = [{e["lemma_id"] for e in by_form[word]} for word in forms]
    by_id = defaultdict(list)
    for idx, lids in enumerate(ids):
        for lid in lids:
            by_id[lid].append(idx)
    witnesses, training_ids = {}, set()
    for line in native.records(FIT):
        for span, label in zip(line["words"], line["labels"], strict=True):
            form = tuple(line["source"][span["word"]])
            witnesses.setdefault(form, span["id"])
            training_ids.add(label["lemma_id"])
    return forms, by_form, ids, by_id, sorted(witnesses), witnesses, training_ids


def length_buckets(forms):
    index = defaultdict(list)
    for i, word in enumerate(forms):
        index[len(word)].append(i)
    return [
        (np.asarray(indices), np.array([forms[i] for i in indices], dtype=np.int32))
        for indices in index.values()
    ]


def dynamic(query, buckets, count):
    """Wagner–Fischer with separate rows for different same-length candidate words."""
    distances = np.empty(count, dtype=np.int32)
    for indices, matrix in buckets:
        size, width = matrix.shape
        previous = np.broadcast_to(
            np.arange(width + 1)[:, None], (width + 1, size)
        ).copy()
        current = np.empty_like(previous)
        for j, sign in enumerate(query, 1):
            current[0] = j
            for i in range(width):
                current[i + 1] = np.minimum(
                    np.minimum(previous[i + 1] + 1, current[i] + 1),
                    previous[i] + (matrix[:, i] != sign),
                )
            previous, current = current, previous
        distances[indices] = previous[-1]
    return distances


def classify(f, d, g, id_count):
    if g is None:
        return "absent"
    if g > d:
        return "farther_gold"
    native.check(g == d, "Gold dictionary distance smaller than global minimum")
    if d == f:
        return "equal_to_fit"
    if d > f:
        return "worse_than_fit"
    return "ambiguous_closer" if id_count > 1 else "unique_recovered"


def witness(entry):
    return {
        k: entry[k]
        for k in ("edition", "row", "lemma_id", "word_id", "word_index", "spelling")
        if k in entry
    }


def prepare_cases():
    forms, provenance, lemma_sets, by_id, train, fit_addresses, fit_ids = stores()
    bank = sorted(set(forms).union(train))
    ref = {w: i for i, w in enumerate(bank)}
    di, fi = np.array([ref[w] for w in forms]), np.array([ref[w] for w in train])
    signs = {sign: i + 1 for i, sign in enumerate(sorted({s for w in bank for s in w}))}
    encoded = [tuple(signs[s] for s in w) for w in bank]
    buckets = length_buckets(encoded)
    strings = ["".join(map(chr, word)) for word in encoded]
    records = [r for r in native.records(ASSESS / "scores.jsonl.gz") if not r["known"]]
    native.check(
        Counter(r["split"] for r in records) == {"dev": 330, "test": 331},
        "Retrospective subset",
    )
    # Cache by physical form as identical crops can have different attached lemma IDs.
    # Within a cache entry retain minima and the per-lemma minimum for the asked IDs only.
    asks = defaultdict(set)
    for r in records:
        asks[r["form_sha256"]].add(r["gold"])
    cache, ledger, witnesses_checked = {}, [], 0
    with ZipFile(RELEASE / "pixels.zip") as images:
        for r in records:
            raw = images.read(r["focal_png"] + ".png")
            native.check(native.H(raw) == r["focal_png"], "Wrong focal bytes")
            (keys,) = native.read(raw)
            form_hash = native.H(native.dump(keys))
            native.check(form_hash == r["form_sha256"], "Wrong pictured query")
            if form_hash not in cache:
                q = [signs.setdefault(k, len(signs) + 1) for k in keys]
                v = dynamic(q, buckets, len(bank))
                independent = process.cdist(
                    ["".join(map(chr, q))],
                    strings,
                    scorer=Levenshtein.distance,
                    dtype=np.int32,
                    workers=1,
                )[0]
                native.check(
                    np.array_equal(v, independent),
                    "Disagreement on unrestricted distances",
                )
                dv, fv = v[di], v[fi]
                f = int(fv.min())
                d = int(dv.min())
                t = np.flatnonzero(dv == d).tolist()
                fit_ix = int(fv.argmin())
                nearest_gold = {}
                for lid in asks[form_hash]:
                    candidates = by_id.get(lid)
                    if candidates:
                        ix = candidates[int(np.argmin(dv[candidates]))]
                        nearest_gold[lid] = (ix, int(dv[ix]))
                cache[form_hash] = f, fit_ix, int((fv == f).sum()), d, t, nearest_gold
                witnesses_checked += len(bank)
            f, fit_ix, nfit, d, ties, nearest_gold = cache[form_hash]
            gold = r["gold"]
            labels = sorted(set.union(*(lemma_sets[idx] for idx in ties)))
            gold_ix, g = nearest_gold.get(gold, (None, None))
            cat = classify(f, d, g, len(labels))
            eligible = d < f and len(labels) == 1
            native.check(
                (gold in fit_ids) == r["gold_in_fit"]
                and (gold in by_id) == r["gold_in_dictionary"],
                "Wrong inventory membership",
            )
            native.check(
                f == r["train_distance"]
                and f > 0
                and (d if d < f else None) == r["dictionary_distance"]
                and (ties if d < f else []) == r["witness_indices"]
                and (labels if d < f else []) == r["tied_lemmas"]
                and eligible == r["eligible"],
                "Recorded strict distance/eligibility differs",
            )
            native.check(
                r["full"] == (labels[0] if eligible else r["baseline"])
                and r["exact"] == (r["full"] if d == 0 else r["baseline"]),
                "Frozen routing discrepancy",
            )
            native.check((g == d) == (gold in labels), "ID membership mismatch")
            if gold not in fit_ids:
                native.check(
                    (cat == "unique_recovered") == (r["full"] == gold),
                    "Recovery discrepancy",
                )
            gold_witness = None
            if gold_ix is not None:
                form = forms[gold_ix]
                entry = next(e for e in provenance[form] if e["lemma_id"] == gold)
                gold_witness = dict(index=gold_ix, keys=form, entry=witness(entry))
            form = forms[ties[0]]
            ledger.append(
                dict(
                    **{
                        k: r[k]
                        for k in (
                            "id",
                            "split",
                            "component",
                            "source",
                            "focal_png",
                            "word",
                            "start",
                            "end",
                            "form_sha256",
                            "baseline",
                            "full",
                            "exact",
                            "gold",
                            "gold_in_fit",
                            "gold_in_dictionary",
                        )
                    },
                    keys=keys,
                    F=f,
                    D=d,
                    G=g,
                    nearest_dict_ids=labels,
                    nearest_dict_indices=ties,
                    category=cat,
                    fit_witness=dict(
                        keys=train[fit_ix],
                        id=fit_addresses[train[fit_ix]],
                        tied_fit_forms=nfit,
                    ),
                    dictionary_witness=dict(
                        index=ties[0], keys=form, entry=witness(provenance[form][0])
                    ),
                    attached_id_witness=gold_witness,
                )
            )
    return ledger, dict(
        distinct_queries=len(cache),
        distinct_bank_forms=len(bank),
        dictionary_forms=len(forms),
        fit_forms=len(train),
        verified_distances=witnesses_checked,
    )


def ceiling(rs, eligible):
    part = [r for r in rs if eligible(r)]
    gains = losses = at_risk = eligible_hits = possible_losses = 0
    for r in part:
        correct = r["gold"] == r["baseline"]
        labels = r["nearest_dict_ids"]
        available = r["gold"] in labels
        eligible_hits += available
        gains += available and not correct
        losses += correct and not available
        at_risk += correct
        possible_losses += correct and any(lid != r["gold"] for lid in labels)
    baseline = sum(r["gold"] == r["baseline"] for r in rs)
    return dict(
        eligible=len(part),
        eligible_correct_baseline=at_risk,
        eligible_gold_in_nearest=eligible_hits,
        eligible_multi_id=sum(len(r["nearest_dict_ids"]) > 1 for r in part),
        recoverable_gains=gains,
        forced_losses=losses,
        baseline_hits_exposed_to_any_wrong_id=possible_losses,
        must_select_ceiling=baseline + gains - losses,
        optional_fallback_ceiling=baseline + gains,
    )


def describe(rs):
    def measured(name):
        ok = [r[name] == r["gold"] for r in rs]
        base = [r["baseline"] == r["gold"] for r in rs]
        return dict(
            hits=sum(ok),
            gains=sum(a and not b for a, b in zip(ok, base)),
            losses=sum(b and not a for a, b in zip(ok, base)),
        )

    hist = {}
    for k in CATEGORIES:
        part = [r for r in rs if r["category"] == k]
        hist[k] = dict(
            n=len(part),
            exact=sum(r["D"] == 0 for r in part),
            edit=sum(r["D"] > 0 for r in part),
            distinct_tied_ids=Counter(len(r["nearest_dict_ids"]) for r in part),
            tied_forms=Counter(len(r["nearest_dict_indices"]) for r in part),
        )
    return dict(
        n=len(rs),
        baseline=measured("baseline"),
        exact_only=measured("exact"),
        full=measured("full"),
        categories=hist,
        strict=ceiling(rs, lambda r: r["D"] < r["F"]),
        inclusive=ceiling(rs, lambda r: r["D"] <= r["F"]),
        unrestricted=ceiling(rs, lambda r: True),
        equality_band=ceiling(rs, lambda r: r["D"] == r["F"]),
    )


def run():
    native.check(native.file_hash(PROTOCOL) == PROTOCOL_SHA, "Changed registration")
    rows, verification = prepare_cases()
    result = {}
    for split in ("dev", "test", "pooled"):
        selected = [r for r in rows if split == "pooled" or r["split"] == split]
        result[split] = {
            key: describe(part)
            for key, part in (
                ("all", selected),
                ("outside_fit", [r for r in selected if not r["gold_in_fit"]]),
                ("in_fit", [r for r in selected if r["gold_in_fit"]]),
            )
        }
    native.check(
        result["pooled"]["outside_fit"]["n"] == 208
        and result["pooled"]["outside_fit"]["full"]["hits"] == 43,
        "Wrong historical cohort",
    )
    packed = gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)
    receipt = dict(
        protocol_sha256=PROTOCOL_SHA,
        source_result_sha256=RESULT_SHA,
        production_sha256=FREEZE_SHA,
        code_sha256=native.file_hash(__file__),
        words_sha256=native.H(packed),
        verification=verification,
        splits=result,
    )
    OUT.mkdir(exist_ok=True)
    for k, v in {
        "words.jsonl.gz": packed,
        "result.json": native.dump(receipt) + b"\n",
    }.items():
        path = OUT / k
        if path.exists():
            native.check(path.read_bytes() == v, "Existing ceiling differs")
        else:
            path.write_bytes(v)
    print(native.file_hash(OUT / "result.json"), verification)


if __name__ == "__main__":
    run()
