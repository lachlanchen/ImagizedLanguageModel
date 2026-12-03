"""Join masked judgments only after both ballots seal; audit the original frozen outputs."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts import review_classical_evidence as review
from scripts.etym import prepare_duan_commentary as data

ARMS = review.producer.ARMS
PUBLIC = review.PUBLIC
PRIVATE = review.PRIVATE
FIELDS = review.SCHEMA | {"spurious_pronunciation": ["yes", "no", "indeterminate"]}


def whole(v):
    return (
        v["support"] in ("direct", "inferred")
        and v["relation"] == "supported"
        and v["complete"] == "yes"
        and v["specific"] == "yes"
        and all(
            v[k] == "no"
            for k in ("wrong_topic", "other_unsupported", "attribution_error")
        )
    )


def agreement(pairs):
    n = len(pairs)
    ca, cb = (Counter(p[k] for p in pairs) for k in range(2))
    equal = sum(a == b for a, b in pairs)
    expected = Fraction(sum(c * cb[a] for a, c in ca.items()), n * n)
    observed = Fraction(equal, n)
    return dict(
        n=n,
        equal=equal,
        agreement=float(observed),
        kappa=float((observed - expected) / (1 - expected)) if expected < 1 else None,
    )


def paired(outcomes, arm):
    table = Counter((r["learned"], r[arm]) for r in outcomes)
    return dict(
        both=table[1, 1], gains=table[1, 0], losses=table[0, 1], neither=table[0, 0]
    )


def ballot(slot, expected, freeze, cases):
    key = json.loads((PRIVATE / "assignment" / f"key_{slot}.json").read_bytes())
    packet = PUBLIC / "packets" / f"packet_{slot}.json"
    review.bind(packet, key["packet_sha256"])
    p = json.loads(packet.read_bytes())
    review.bind(packet.parent / "images.zip", p["images_sha256"])
    ballots = PRIVATE / f"votes_{slot}.json"
    review.bind(ballots, expected)
    b = json.loads(ballots.read_bytes())
    review.check(
        b["reviewer"]
        and b["familiarity"]
        and b["packet_sha256"] == key["packet_sha256"]
        and key["freeze"] == freeze,
        "Wrong reviewer packet or missing disclosure",
    )
    votes = {v["id"]: v for v in b["votes"]}
    m = key["mapping"]
    review.check(
        len(votes) == len(b["votes"]) == len(p["cards"]) == len(m)
        and set(m) == votes.keys() == {c["id"] for c in p["cards"]},
        "Ballot coverage mismatch",
    )
    joined = {}
    for c in p["cards"]:
        v = votes[c["id"]]
        r = cases[m[c["id"]]["id"]]
        check = review.check
        check(
            all(v.get(k) in choices for k, choices in FIELDS.items())
            and bool(v["reason"].strip()),
            "Incomplete card " + c["id"],
        )
        check(
            isinstance(v["claim"], str) and isinstance(v["witnesses"], list),
            "Missing source annotation",
        )
        units = {u["id"]: u["text"] for u in c["units"]}
        if v["support"] in ("direct", "inferred"):
            check(
                bool(v["witnesses"]) and bool(v["claim"].strip()),
                "Unaddressed source support: " + c["id"],
            )
        for w in v["witnesses"]:
            check(
                w["unit"] in units and w["quote"] and w["quote"] in units[w["unit"]],
                "Incorrect unit excerpt: " + c["id"],
            )
        for arm in m[c["id"]]["arms"]:
            check((r["id"], arm) not in joined, "Duplicate arm")
            check(
                (
                    c["head_png"],
                    c["lemma_png"],
                    c["original_evidence_png"],
                    c["answer_png"],
                )
                == (r["head"], r["source"], r["page"], r["arms"][arm]["png"]),
                "Masked arm mismatch",
            )
            joined[r["id"], arm] = v
    return joined, b, key


def summarize(votes, ids):
    counts = {}
    for arm in ARMS:
        vs = [votes[i, arm] for i in ids]
        direct = [v for v in vs if v["support"] == "direct"]
        counts[arm] = dict(
            whole=sum(map(whole, vs)),
            direct=len(direct),
            relation_among_direct=sum(v["relation"] == "supported" for v in direct),
            directly_stated_without_relation=sum(
                v["relation"] != "supported" for v in direct
            ),
            wrong_topic=sum(v["wrong_topic"] == "yes" for v in vs),
            details={k: dict(Counter(v[k] for v in vs)) for k in FIELDS},
        )
    outcomes = [{arm: whole(votes[i, arm]) for arm in ARMS} for i in ids]
    return dict(counts=counts, paired={a: paired(outcomes, a) for a in ARMS[1:]})


def manual_numbers(cases, freeze, a_sha, b_sha, pixels):
    byid = {r["id"]: r for r in cases}
    ids = json.loads((review.RES / "reservation.json").read_bytes())["panel_ids"]
    va, ba, ka = ballot("A", a_sha, freeze, byid)
    vb, bb, kb = ballot("B", b_sha, freeze, byid)
    check = review.check
    keys = {(i, a) for i in ids for a in ARMS}
    check(va.keys() == vb.keys() == keys, "Wrong reviewed arms or families")
    check(not (ka["mapping"].keys() & kb["mapping"].keys()), "Reviewer IDs reused")
    check(ba["reviewer"] != bb["reviewer"], "Same reviewer")
    outcomes = [{a: whole(va[i, a]) and whole(vb[i, a]) for a in ARMS} for i in ids]
    pairs = {a: paired(outcomes, a) for a in ARMS[1:]}
    independent = sorted(
        {(i, byid[i]["arms"][a]["png"]): (i, a) for i, a in sorted(keys)}.values()
    )

    def agreements(group):
        return {
            k: agreement([(va[i, a][k], vb[i, a][k]) for i, a in group]) for k in FIELDS
        } | {"whole": agreement([(whole(va[i, a]), whole(vb[i, a])) for i, a in group])}

    flags = {
        a: pairs[a]["gains"] > pairs[a]["losses"]
        for a in ("exchanged", "bm25", "quote_only")
    }
    complete = dict(
        A=summarize(va, ids),
        B=summarize(vb, ids),
        both=dict(counts={a: sum(r[a] for r in outcomes) for a in ARMS}, paired=pairs),
        qualifiers=flags,
        qualified=all(flags.values()),
        independent_cards=len(independent),
        arm_instances=len(keys),
        agreements_deduplicated=agreements(independent),
        agreements_arm_instances=agreements(sorted(keys)),
        freeze=freeze,
        ballot_sha256=dict(A=a_sha, B=b_sha),
        reviewers={
            s: {k: b[k] for k in ("reviewer", "familiarity", "packet_sha256")}
            for s, b in [("A", ba), ("B", bb)]
        },
    )
    byquote = {}
    for arm in ARMS:
        split = defaultdict(list)
        for ident in ids:
            r = byid[ident]
            units = [tuple(u["keys"]) for u in r["units"]]
            excerpts = set(units) | {
                units[j] + units[j + 1]
                for j in range(len(units) - 1)
                if r["units"][j]["join_next"]
            }
            answer = pixels[r["arms"][arm]["png"]]
            label = (
                "blank"
                if not answer
                else ("original_passage" if answer in excerpts else "other")
            )
            split[label].append(ident)
        byquote[arm] = {
            label: dict(
                n=len(group),
                both_whole=sum(whole(va[i, arm]) and whole(vb[i, arm]) for i in group),
                wrong_topic_A=sum(va[i, arm]["wrong_topic"] == "yes" for i in group),
                wrong_topic_B=sum(vb[i, arm]["wrong_topic"] == "yes" for i in group),
                relation_supported_A=sum(
                    va[i, arm]["relation"] == "supported" for i in group
                ),
                relation_supported_B=sum(
                    vb[i, arm]["relation"] == "supported" for i in group
                ),
            )
            for label, group in split.items()
        }
    complete["by_original_quotation"] = byquote
    rows = [
        dict(
            id=i,
            arm=a,
            png=byid[i]["arms"][a]["png"],
            A=va[i, a]["id"],
            B=vb[i, a]["id"],
            whole_A=whole(va[i, a]),
            whole_B=whole(vb[i, a]),
        )
        for i in ids
        for a in ARMS
    ]
    selected = {}
    for ident, result in zip(ids, outcomes, strict=True):
        for name, yes in (
            ("first_gain_vs_bm25", result["learned"] and not result["bm25"]),
            ("first_loss_vs_bm25", result["bm25"] and not result["learned"]),
            ("first_joint_support", result["learned"]),
            ("first_joint_miss", not result["learned"]),
            (
                "first_wrong_topic_with_evidence",
                byid[ident]["units"]
                and va[ident, "learned"]["wrong_topic"]
                == vb[ident, "learned"]["wrong_topic"]
                == "yes",
            ),
        ):
            if yes:
                selected.setdefault(name, ident)
    complete["specimen_ids"] = selected
    return complete, rows, ka, kb


def reference_strings(cases):
    roster = list(data.read_rows(review.RES / "sources.jsonl.gz"))
    chosen = {r["raw_row"]: r for r in roster}
    out = {}
    review.bind(data.SOURCE, data.SOURCE_HASH)
    with gzip.open(data.SOURCE, "rb") as z:
        for num, line in enumerate(z):
            if num not in chosen:
                continue
            r = chosen[num]
            src = json.loads(line)
            review.check(
                "duan/" + str(src["id"]) == r["entry_id"]
                and src["char"] == r["headword"],
                "Wrong target entry",
            )
            review.check(
                data.normalize(src["notes"][r["ordinal"]]["text"]) == r["lemma"],
                "Changed source ordinal",
            )
            out[r["id"]] = [
                (r["entry_id"] + "/note/" + str(j), data.normalize(n["note"]))
                for j, n in enumerate(src["notes"])
                if data.normalize(n["text"]) == r["lemma"] and data.normalize(n["note"])
            ]
    review.check(set(out) == {r["id"] for r in cases}, "Missing reserved family")
    return out


def objective(cases, pixels):
    reference = reference_strings(cases)
    alphabet = {c for refs in reference.values() for _, text in refs for c in text}
    codes, bank, *_ = data.make_palette([{"pairs": [("".join(sorted(alphabet)), "")]}])
    keys = {c: sha256(bank[i]).hexdigest() for c, i in codes.items()}

    def seq(text):
        return tuple(keys[c] for c in text) if all(c in keys for c in text) else None

    olds = {
        s: {tuple(n["query"]) for e in data.inputs(s) for n in e["notes"]}
        for s in data.SPLITS
    }
    with gzip.open(review.cli.MODEL.parent / "training.json.gz", "rb") as f:
        train = set(json.load(f)["note_sequence_sha256"])
    ledger = []
    counts = {a: Counter() for a in ARMS}
    for r in cases:
        refs = [(i, seq(t)) for i, t in reference[r["id"]]]
        eligible = {s for _, s in refs if s is not None}
        units = [tuple(u["keys"]) for u in r["units"]]
        source_set = set().union(*units)
        complete_quotes = set(units) | {
            units[j] + units[j + 1]
            for j in range(len(units) - 1)
            if r["units"][j]["join_next"]
        }
        measures = {}
        for arm, v in r["arms"].items():
            answer = pixels[v["png"]]
            ended = v["status"] == "end"
            exact = ended and answer in eligible
            quoted = bool(answer) and any(
                len(answer) <= len(u)
                and any(
                    answer == u[j : j + len(answer)]
                    for j in range(len(u) - len(answer) + 1)
                )
                for u in units
            )
            fullunit = answer in units
            all_source = bool(answer) and all(k in source_set for k in answer)
            new = review.producer.seqhash(answer) not in train
            review.check(v["verbatim_train"] == (not new), "Training novelty differs")
            measures[arm] = dict(
                exact=exact,
                ended=ended,
                empty=not answer,
                novel_nonempty=bool(answer) and new,
                verbatim_training_note=not new,
                exact_novel=exact and new,
                exact_single_unit=fullunit,
                exact_original_passage=answer in complete_quotes,
                contiguous_within_unit=quoted,
                all_glyphs_on_original_page=all_source,
                full_emitted_quote=bool(answer)
                and tuple(v.get("quote") or ()) == answer,
            )
            counts[arm].update(measures[arm])
        ledger.append(
            dict(
                id=r["id"],
                headword=r["headword"],
                original_page_units=len(units),
                note_ids=[i for i, _ in refs],
                renderable_notes=sum(s is not None for _, s in refs),
                cross_split_reference_repeats={
                    s: sum(x in values for _, x in refs if x is not None)
                    for s, values in olds.items()
                },
                arms=measures,
            )
        )
    return ledger, dict(
        cohort=len(ledger),
        referenced=sum(bool(r["note_ids"]) for r in ledger),
        comparable=sum(bool(r["renderable_notes"]) for r in ledger),
        reference_links=sum(len(r["note_ids"]) for r in ledger),
        renderable_links=sum(r["renderable_notes"] for r in ledger),
        missing_pages=sum(not r["original_page_units"] for r in ledger),
        repeats={
            s: sum(r["cross_split_reference_repeats"][s] for r in ledger) for s in olds
        },
        arms=counts,
    )


def run(freeze, a_sha, b_sha):
    # The scoring process authenticates all arms independently of the masking process.
    cases, pixels, labels, count = review.verify(freeze)
    semantics, votes, ka, kb = manual_numbers(cases, freeze, a_sha, b_sha, pixels)
    ledger, numeric = objective(cases, pixels)
    with TemporaryDirectory(dir=PUBLIC) as tmp:
        stage = Path(tmp)
        byid = {r["id"]: r for r in cases}
        roster = {r["id"]: r for r in data.read_rows(review.RES / "sources.jsonl.gz")}
        with ZipFile(review.GEN / "pixels.zip") as original, ZipFile(
            stage / "specimens.zip", "w"
        ) as out:
            for kind, ident in semantics["specimen_ids"].items():
                r = byid[ident]
                files = dict(
                    head=r["head"],
                    lemma=r["source"],
                    page=r["page"],
                    donor_page=r["donor_page"],
                    spelling=r["field"],
                )
                files.update({arm: v["png"] for arm, v in r["arms"].items()})
                files.update(
                    {f"unit_{j+1:02d}": u["png"] for j, u in enumerate(r["units"])}
                )
                donor = byid[r["donor_id"]]
                sidecar = dict(
                    id=ident,
                    headword=r["headword"],
                    lemma=roster[ident]["lemma"],
                    edition=r["edition"],
                    units=r["units"],
                    donor_id=r["donor_id"],
                    donor_headword=donor["headword"],
                    donor_units=donor["units"],
                    reads={
                        arm: review.reading(pixels[v["png"]], labels)
                        for arm, v in r["arms"].items()
                    },
                    witnesses={arm: v["witness"] for arm, v in r["arms"].items()},
                    original_png_sha256=files,
                )
                for name, digest in files.items():
                    out.writestr(
                        ZipInfo(f"{kind}/{name}.png"), review.archived(original, digest)
                    )
                out.writestr(ZipInfo(f"{kind}/source.json"), data.line(sidecar))
        for slot in ("A", "B"):
            shutil.copyfile(
                PRIVATE / f"votes_{slot}.json", stage / f"votes_{slot}.json"
            )
        review.save(stage / "review_keys.json", dict(A=ka, B=kb))
        data.write_gzip(stage / "scores.jsonl.gz", map(data.line, ledger))
        review.save(stage / "joined_votes.json", votes)
        result = dict(
            freeze=freeze,
            verified_pngs=count,
            verified_answers=len(cases) * len(ARMS),
            semantic=semantics,
            physical=numeric,
            files={p.name: data.hashfile(p) for p in stage.iterdir()},
        )
        review.save(stage / "score.json", result)
        for p in stage.iterdir():
            dest = PUBLIC / p.name
            if dest.exists():
                review.bind(dest, data.hashfile(p))
            else:
                p.rename(dest)
    print(
        json.dumps(
            dict(
                both=semantics["both"],
                qualified=semantics["qualified"],
                verified_pngs=count,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("freeze-sha256", "a-sha256", "b-sha256"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    run(args.freeze_sha256, args.a_sha256, args.b_sha256)
