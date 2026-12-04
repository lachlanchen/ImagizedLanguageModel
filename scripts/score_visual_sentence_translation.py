"""Authenticate frozen native translations, score exact wording and rank English reference groups."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json

import numpy as np

from scripts import assess_visual_usage as a
from scripts import reserve_visual_sentence_translation as reserve

PUBLIC = reserve.OUT
RELEASE = reserve.ROOT / "references/evidence/visual_sentence_translation"
ARMS = ("genuine_free", "shuffled_free", "hybrid", "nearest", "lexical", "exchanged")
STUDENTS = ("genuine", "permuted")
CACHE_SHA = "8caa533ad8d76f48749162df4f38aa7c94955f8b3133367920169cfed3bf3123"
CHAR_SHA = "e14fb93d92940a741de203cadf288a447aad0f27a0add0352ae740c7212c9995"
TERMINAL = {"eos", "copied_end"}


def pin(path, sha):
    a.require(a.hashfile(path) == sha, f"Digest mismatch for {path}")


def authenticated(seal, panel_sha):
    from scripts.etym import visual_translation_partition as data

    reservation = json.loads(reserve.checked(PUBLIC / "reservation.json", panel_sha))
    reserve.checked(reserve.PROTOCOL, reservation["protocol_sha256"])
    pin(data.RECEIPT, reservation["partition_sha256"])
    receipt = json.loads(reserve.checked(RELEASE / "freeze.json", seal))
    a.require(
        receipt["sources"] == 256
        and receipt["bindings"][str((PUBLIC / "reservation.json").relative_to(reserve.ROOT))]
        == panel_sha,
        "Freeze does not bind the reserved assessment",
    )
    for name in ("emissions.json", "pixels.zip", "students.npz"):
        pin(RELEASE / name, receipt["files"][name])
    for name, expected in receipt["bindings"].items():
        path = (reserve.ROOT / name).resolve()
        a.require(
            path.is_relative_to(reserve.ROOT)
            and "test.references" not in name
            and "test.sources" not in name
            and path != data.PRIVATE / "references.jsonl.gz",
            "Unexpected release binding",
        )
        pin(path, expected)
    cases = a.read(RELEASE / "emissions.json")["cases"]
    pixels = a.read_pixels(RELEASE / "pixels.zip")
    with np.load(RELEASE / "students.npz", allow_pickle=False) as archive:
        a.require(set(archive.files) == set(STUDENTS), "Missing or unexpected student")
        students = {k: archive[k] for k in STUDENTS}
    a.require(
        all(
            x.dtype == np.float32 and x.shape == (256, 1024) and np.all(np.isfinite(x))
            for x in students.values()
        ),
        "Invalid student vectors",
    )
    roster = list(
        map(
            json.loads,
            reserve.checked(
                data.PUBLIC / "sources.jsonl", reservation["source_roster_sha256"]
            ).splitlines(),
        )
    )
    a.require(
        reserve.select(roster) == reservation["panel"] and len(cases) == 256,
        "Changed source population",
    )
    for c, source, raw in zip(cases, roster, data.inputs(), strict=True):
        a.require(
            c["id"] == source["id"] == raw.id
            and c["domain"] == source["domain"] == raw.domain
            and c["source"] == source["png_sha256"] == sha256(raw.png).hexdigest()
            and c["source"] in pixels
            and raw.component == source["component"],
            "Source order or PNG mismatch",
        )
        a.require(set(c["arms"]) == set(ARMS), "Wrong set of translation arms")
        for arm, answer in c["arms"].items():
            seq = pixels[answer["png"]]
            stop = answer["stop"]
            a.require(
                isinstance(answer["length"], int)
                and not isinstance(answer["length"], bool)
                and len(seq) == answer["length"]
                and stop in TERMINAL | {"cap"},
                "Wrong output length or termination",
            )
            if arm in ("nearest", "lexical"):
                a.require(stop == "copied_end" and len(seq) > 0, "Retrieval lacks a complete exemplar")
            if arm in ("genuine_free", "shuffled_free"):
                a.require(stop in ("eos", "cap"), "Free response marked as copied")
            if stop != "copied_end":
                a.require(len(seq) <= 192 and (stop != "cap" or len(seq) == 192), "Invalid event cap")
    for domain in reserve.DOMAINS:
        part = [c for c in cases if c["domain"] == domain]
        for c, donor in zip(part, part[1:] + part[:1], strict=True):
            exchanged, baseline = c["arms"]["exchanged"], donor["arms"]["hybrid"]
            a.require(
                exchanged["donor_id"] == donor["id"]
                and all(exchanged[k] == baseline[k] for k in ("png", "stop", "length")),
                "Broken within-domain exchange",
            )
    return cases, pixels, students, reservation


def reference_rows(cases, pixels, seal):
    from scripts.etym import visual_translation_partition as data

    chars = json.loads(reserve.checked(data.corpus.OUT / "characters.json", CHAR_SHA))
    readings = {}
    for ch, key in chars.items():
        readings.setdefault(key, []).append(ch)
    refs = list(data.references(freeze_path=RELEASE / "freeze.json", freeze_sha256=seal))
    for c, ref in zip(cases, refs, strict=True):
        a.require(
            c["id"] == ref.id
            and len(ref.original_ids)
            == len(ref.translations)
            == len(ref.target_keys)
            == len(ref.teacher_indices)
            == len(ref.credits)
            and bool(ref.target_keys),
            "Misaligned references",
        )
        a.verify_text(ref.source_text, pixels[c["source"]], readings)
        for text, seq in zip(ref.translations, ref.target_keys, strict=True):
            a.require(bool(seq), "Empty reference")
            a.verify_text(text, seq, readings)
    return refs, readings


def group_ranks(queries, alternatives):
    """Conservative within-domain ranks after max cosine over each candidate's translations."""
    q = np.asarray(queries, dtype=np.float64)
    counts = [len(group) for group in alternatives]
    a.require(q.ndim == 2 and len(q) == len(counts) and all(counts), "Incomplete comparison groups")
    refs = np.concatenate(alternatives, axis=0).astype(np.float64)
    a.require(
        np.isfinite(q).all() and np.isfinite(refs).all() and refs.shape[1] == q.shape[1],
        "Invalid embedding coordinates",
    )
    rn = np.linalg.norm(refs, axis=1, keepdims=True)
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    a.require(np.all(rn > 0), "Zero reference vector")
    # A zero student stays at the origin, tying every reference group.
    q = np.divide(q, qn, out=np.zeros_like(q), where=qn > 0)
    cosine = q @ (refs / rn).T
    starts = np.cumsum([0] + counts[:-1])
    scores = np.maximum.reduceat(cosine, starts, axis=1)
    own = scores.diagonal()
    ranks = (scores >= own[:, None]).sum(1)
    return ranks, own, (scores == own[:, None]).sum(1) - 1


def fit_membership(cases, pixels, fit_rows):
    wanted = {pixels[v["png"]] for c in cases for v in c["arms"].values()}
    copies = {}
    for c in cases:
        for name in ("nearest", "lexical"):
            f = c["arms"][name]
            seq = pixels[f["png"]]
            a.require(copies.setdefault(f["row_id"], seq) == seq, "Conflicting retrieved row")
    unresolved = set(copies)
    found = set()
    for row in fit_rows:
        if row.id in unresolved:
            a.require(
                copies[row.id] == row.en, "Retrieved answer differs from original FIT translation"
            )
            unresolved.remove(row.id)
        if row.en in wanted:
            found.add(row.en)
    a.require(not unresolved, "Missing FIT address for a retrieved answer")
    return found


def score(cases, pixels, students, refs, cache, seal, enrolled):
    rows = []
    for c, ref in zip(cases, refs, strict=True):
        results = {}
        for arm, f in c["arms"].items():
            seq = pixels[f["png"]]
            matches = [i for i, t in enumerate(ref.target_keys) if seq == t]
            results[arm] = dict(
                png=f["png"],
                length=len(seq),
                stop=f["stop"],
                verbatim_fit=seq in enrolled,
                matched_alternatives=matches,
                exact=bool(seq) and bool(matches) and f["stop"] in TERMINAL,
            )
        rows.append(
            dict(
                id=c["id"],
                domain=c["domain"],
                alternatives=len(ref.original_ids),
                original_ids=list(ref.original_ids),
                teacher_indices=list(ref.teacher_indices),
                source_credits=list(ref.credits),
                arms=results,
                ranks={},
            )
        )
    for d in reserve.DOMAINS:
        idx = [i for i, c in enumerate(cases) if c["domain"] == d]
        groups = []
        for i in idx:
            vecs = []
            for rid, target_index in zip(refs[i].original_ids, refs[i].teacher_indices, strict=True):
                a.require(cache.rows[rid][1] == target_index, "English vector-index mismatch")
                vecs.append(cache[rid])
            groups.append(np.stack(vecs))
        for arm, student in students.items():
            ranks, own, ties = group_ranks(student[idx], groups)
            for i, rank, cosine, equal in zip(idx, ranks, own, ties, strict=True):
                rows[i]["ranks"][arm] = dict(
                    rank=int(rank), own_cosine=float(cosine), tied_rivals=int(equal)
                )
    stats = {}
    for d in (*reserve.DOMAINS, "all"):
        part = [r for r in rows if d == "all" or r["domain"] == d]
        arms = {}
        for arm in ARMS:
            outputs = [r["arms"][arm] for r in part]
            arms[arm] = dict(
                exact=sum(f["exact"] for f in outputs),
                stops=dict(Counter(f["stop"] for f in outputs)),
                empty=sum(f["length"] == 0 for f in outputs),
                verbatim_fit=sum(f["verbatim_fit"] for f in outputs),
                complete_outside_fit=sum(
                    f["length"] > 0 and f["stop"] in TERMINAL and not f["verbatim_fit"] for f in outputs
                ),
                length=a.lengths([f["length"] for f in outputs]),
                distinct_native=len({pixels[f["png"]] for f in outputs}),
            )
        ranking = {}
        for arm in STUDENTS:
            ranks = np.array([r["ranks"][arm]["rank"] for r in part])
            ranking[arm] = dict(
                strict_top1=int((ranks == 1).sum()),
                top8=int((ranks <= 8).sum()),
                mrr=float((1 / ranks).mean()),
                median_rank=float(np.median(ranks)),
                queries_with_tied_rival=sum(r["ranks"][arm]["tied_rivals"] > 0 for r in part),
            )
        pair = Counter(
            (r["ranks"]["genuine"]["rank"] == 1, r["ranks"]["permuted"]["rank"] == 1) for r in part
        )
        stats[d] = dict(
            n=len(part),
            alternatives=sum(r["alternatives"] for r in part),
            alternative_counts=dict(Counter(r["alternatives"] for r in part)),
            arms=arms,
            ranks=ranking,
            paired_top1=dict(
                gains=pair[True, False],
                losses=pair[False, True],
                both=pair[True, True],
                neither=pair[False, False],
            ),
        )
    ledger = PUBLIC / "scores.jsonl.gz"
    a.save(
        ledger,
        gzip.compress(
            b"".join(
                (json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode() for r in rows
            ),
            mtime=0,
        ),
    )
    a.save(
        PUBLIC / "scores.json",
        a.encode(
            dict(
                freeze_sha256=seal,
                cache_sha256=CACHE_SHA,
                rows_sha256=a.hashfile(ledger),
                domains=stats,
            )
        ),
    )


def main():
    from scripts.etym import cache_bilingual_sentence_targets as cache
    from scripts.etym import visual_translation_partition as data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    cases, pixels, students, _ = authenticated(args.freeze_sha256, args.reservation_sha256)
    refs, _ = reference_rows(cases, pixels, args.freeze_sha256)
    targets = cache.Targets(
        reserve.ROOT / "artifacts/bilingual_sentence_targets", expected_sha256=CACHE_SHA
    )
    enrolled = fit_membership(cases, pixels, data.train())
    score(cases, pixels, students, refs, targets, args.freeze_sha256, enrolled)


if __name__ == "__main__":
    main()
