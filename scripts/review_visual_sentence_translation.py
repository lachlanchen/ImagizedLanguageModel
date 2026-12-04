"""Blindly review complete source propositions in the reserved native translation panel."""

import argparse
from collections import Counter, defaultdict
import secrets

import numpy as np

from scripts import assess_visual_dictionary_writer as dictionary
from scripts import assess_visual_usage as a
from scripts import review_visual_usage as mask
from scripts import score_visual_sentence_translation as score
from scripts.score_classical_evidence import agreement

ARMS = score.ARMS
ROLES = ("primary", "secondary")
PRIVATE = score.reserve.ROOT / "artifacts/visual_sentence_translation_assessment"
GROUPS = score.reserve.DOMAINS
COMPARISONS = (
    ("hybrid", "lexical"),
    ("hybrid", "nearest"),
    ("hybrid", "exchanged"),
    ("genuine_free", "shuffled_free"),
)
RUBRIC = (
    "Translate the Chinese source in your own mind, then assess the pictured English response. "
    "Allow faithful paraphrases, idiomatic reorderings and legitimate ambiguity. A phrase may translate a phrase. "
    "Consider actions and participants, polarity, scope, time, quantity and source detail when present. "
    "Record sense_zh (your own Chinese paraphrase), cue (a contiguous source excerpt), a specific reason, "
    "and these fields: fidelity (supported/possible/incompatible/unreadable), grammatical (yes/no), "
    "complete (yes/no, all essential source content), specific (yes/no, preserves important distinctions), "
    "omission (yes/no/indeterminate, material information missing), unsupported (yes/no/indeterminate, added "
    "or contradicted meaning), partial (yes/no, any substantive correct source content), ambiguous (yes/no, "
    "the source permits multiple readings). Judge the entire answer. Conventional English fragments for a "
    "fragmentary source can be grammatical. Double brackets show physically identical glyph readings. "
    "Return {reviewer,familiarity,packet_sha256,votes:[{id,sense_zh,cue,reason,fidelity,grammatical,complete,"
    "specific,omission,unsupported,partial,ambiguous}]} with each opaque id exactly once."
)
FIELDS = (
    "fidelity",
    "grammatical",
    "complete",
    "specific",
    "omission",
    "unsupported",
    "partial",
    "ambiguous",
)


def visible(v):
    return (
        v["fidelity"] == "supported"
        and all(v[k] == "yes" for k in ("grammatical", "complete", "specific"))
        and v["omission"] == v["unsupported"] == "no"
    )


def rate_pairs(left, right, domains, draws):
    left, right = np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
    dif = left.astype(float) - right
    strata = {}
    means = []
    for d in GROUPS:
        which = np.flatnonzero(np.asarray(domains) == d)
        strata[d] = table(left[which], right[which])
        means.append(dif[which][draws[d]].mean(1))
    return dict(
        all=table(left, right),
        by_domain=strata,
        paired_mean=float(np.mean([s["difference"] for s in strata.values()])),
        ci95=np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist(),
    )


def table(left, right):
    return dict(
        gains=int((left & ~right).sum()),
        losses=int((~left & right).sum()),
        both=int((left & right).sum()),
        neither=int((~left & ~right).sum()),
        difference=float(left.mean() - right.mean()),
    )


def decide(contrasts):
    return all(
        contrasts["hybrid_vs_" + k]["all"]["gains"] > contrasts["hybrid_vs_" + k]["all"]["losses"]
        for k in ("lexical", "nearest", "exchanged")
    )


def pack(panel, pixels, refs, readings, seed):
    cards, mapping, members = [], {}, set()
    for c in panel:
        groups = defaultdict(list)
        for arm in ARMS:
            groups[pixels[c["arms"][arm]["png"]]].append(arm)
        for seq, arms in groups.items():
            ans = c["arms"][arms[0]]["png"]
            card_id = mask.h(seed, c["id"], ans)
            cards.append(
                dict(
                    id=card_id,
                    source=refs[c["id"]].source_text,
                    source_png=c["source"],
                    answer=a.readback(seq, readings),
                    answer_png=ans,
                )
            )
            mapping[card_id] = dict(source_id=c["id"], arms=arms)
            members.update((ans, c["source"]))
    a.require(
        len(mapping) == len(cards)
        and sum(len(v["arms"]) for v in mapping.values()) == len(panel) * len(ARMS),
        "Incomplete masked panel",
    )
    return sorted(cards, key=lambda c: c["id"]), mapping, members


def select_panel(cases, res):
    ids = {r["id"] for r in res["panel"]}
    panel = [c for c in cases if c["id"] in ids]
    a.require(Counter(c["domain"] for c in panel) == {d: 16 for d in GROUPS}, "Wrong masked roster")
    return panel


def send_packets(cases, pixels, res, refs, readings, seal):
    panel = select_panel(cases, res)
    by_id = {r.id: r for r in refs}
    opaque = set()
    for role in ROLES:
        key_dir = PRIVATE / "keys"
        seed = key_dir / (role + ".seed")
        if not seed.exists():
            a.save(seed, secrets.token_bytes(32))
            seed.chmod(0o600)
        cards, mapping, members = pack(panel, pixels, by_id, readings, seed.read_bytes())
        a.require(opaque.isdisjoint(mapping), "Repeated opaque ID")
        opaque.update(mapping)
        folder = PRIVATE / role
        a.save(
            folder / "images.zip",
            dictionary.output_zip(score.RELEASE / "pixels.zip", {h + ".png": h for h in members}),
        )
        packet = dict(
            cards=cards,
            rubric=RUBRIC,
            attribution="Chinese inputs are credited Tatoeba and English Wiktionary (via Kaikki) examples. Original source credits accompany the partition. English answers are anonymous outputs.",
            images_sha256=a.hashfile(folder / "images.zip"),
        )
        a.save(folder / "packet.json", a.encode(packet))
        digest = a.hashfile(folder / "packet.json")
        a.save(
            key_dir / (role + ".json"),
            a.encode(dict(freeze_sha256=seal, packet_sha256=digest, mapping=mapping)),
        )
        print(role, len(cards), digest)


def read_votes(panel, pixels, seal, role, ballot_sha):
    folder = PRIVATE / role
    key = a.read(PRIVATE / "keys" / (role + ".json"))
    p = a.read(folder / "packet.json")
    score.pin(folder / "packet.json", key["packet_sha256"])
    score.pin(folder / "images.zip", p["images_sha256"])
    score.pin(folder / "ballot.json", ballot_sha)
    b = a.read(folder / "ballot.json")
    vs = {v["id"]: v for v in b["votes"]}
    a.require(
        b["reviewer"]
        and b["familiarity"]
        and b["packet_sha256"] == key["packet_sha256"]
        and key["freeze_sha256"] == seal,
        "Wrong ballot",
    )
    a.require(
        len(vs) == len(b["votes"]) == len(p["cards"])
        and set(vs) == set(key["mapping"]) == {c["id"] for c in p["cards"]},
        "Missing or duplicate votes",
    )
    src = {c["id"]: c for c in panel}
    joined = {}
    for card in p["cards"]:
        m = key["mapping"][card["id"]]
        c = src[m["source_id"]]
        v = vs[card["id"]]
        a.require(
            card["source_png"] == c["source"]
            and v["sense_zh"].strip()
            and v["reason"].strip()
            and v["cue"]
            and v["cue"] in card["source"],
            "Unbound source or missing individual judgment",
        )
        a.require(
            v["fidelity"] in mask.RATINGS
            and all(v[k] in ("yes", "no", "indeterminate") for k in ("omission", "unsupported"))
            and all(
                v[k] in ("yes", "no")
                for k in ("grammatical", "complete", "specific", "partial", "ambiguous")
            ),
            "Invalid rating",
        )
        for arm in m["arms"]:
            k = c["id"], arm
            a.require(
                k not in joined and pixels[c["arms"][arm]["png"]] == pixels[card["answer_png"]],
                "Masked answer mismatch",
            )
            joined[k] = v
    a.require(len(joined) == len(panel) * len(ARMS), "Incomplete mapped review")
    return joined


def summarize(panel, votes):
    domains = [c["domain"] for c in panel]
    rng = np.random.Generator(np.random.PCG64(20261205))
    draws = {d: rng.integers(domains.count(d), size=(10000, domains.count(d))) for d in GROUPS}
    flags = {}
    arms = {}
    ledger = []
    for arm in ARMS:
        states = []
        totals = {d: Counter() for d in (*GROUPS, "all")}
        for c in panel:
            f = c["arms"][arm]
            v = votes[c["id"], arm]
            ok = bool(f["length"]) and visible(v)
            whole = ok and f["stop"] in score.TERMINAL
            states.append(whole)
            for scope in ("all", c["domain"]):
                ctr = totals[scope]
                ctr["sources"] += 1
                ctr["stopped_whole"] += whole
                ctr["visible_whole"] += ok
                ctr["partial"] += v["partial"] == "yes"
                for field in FIELDS:
                    ctr[field + "_" + v[field]] += 1
            ledger.append(
                dict(
                    id=c["id"],
                    domain=c["domain"],
                    arm=arm,
                    png=f["png"],
                    stop=f["stop"],
                    vote_id=v["id"],
                    visible_whole=ok,
                    whole=whole,
                )
            )
        flags[arm] = np.asarray(states)
        arms[arm] = totals
    contrasts, picks = {}, {}
    for arm, control in COMPARISONS:
        ident = arm + "_vs_" + control
        left, right = flags[arm], flags[control]
        contrasts[ident] = rate_pairs(left, right, domains, draws)
        for label, which in (("gain", left & ~right), ("loss", ~left & right)):
            picks["first_" + label + "_" + ident] = next(
                (c["id"] for c, ok in zip(panel, which, strict=True) if ok), None
            )
    return dict(arms=arms, paired=contrasts, first=picks, passed=decide(contrasts)), ledger


def join(cases, pixels, res, seal, hashes):
    scored = a.read(score.PUBLIC / "scores.json")
    a.require(scored["freeze_sha256"] == seal, "Full-cohort scores differ from release")
    score.pin(score.PUBLIC / "scores.jsonl.gz", scored["rows_sha256"])
    panel = select_panel(cases, res)
    votes = {r: read_votes(panel, pixels, seal, r, hashes[r]) for r in ROLES}
    unique = {
        (c["id"], pixels[f["png"]]): (c["id"], arm) for c in panel for arm, f in c["arms"].items()
    }
    pairs = [(votes["primary"][k], votes["secondary"][k]) for k in unique.values()]
    agrees = {f: agreement([(v[f], w[f]) for v, w in pairs]) for f in FIELDS}
    agrees["visible_whole"] = agreement(
        [
            (bool(seq) and visible(v), bool(seq) and visible(w))
            for (_, seq), (v, w) in zip(unique, pairs, strict=True)
        ]
    )
    a.require(
        hashes["primary"] != hashes["secondary"]
        and {v["id"] for v in votes["primary"].values()}.isdisjoint(
            v["id"] for v in votes["secondary"].values()
        ),
        "Ballots not independently masked",
    )
    results = {}
    for role in ROLES:
        results[role], ledger = summarize(panel, votes[role])
        out = score.PUBLIC / "review" / role
        for name in ("packet.json", "images.zip", "ballot.json"):
            a.save(out / name, (PRIVATE / role / name).read_bytes())
        a.save(out / "mapping.json", (PRIVATE / "keys" / (role + ".json")).read_bytes())
        a.save(out / "joined.json", a.encode(ledger))
    specimens = {}
    by_id = {c["id"]: c for c in panel}
    for label, ident in results["primary"]["first"].items():
        if ident is not None:
            c = by_id[ident]
            specimens[label + "/source.png"] = c["source"]
            for arm, f in c["arms"].items():
                specimens[label + "/" + arm + ".png"] = f["png"]
    a.save(
        score.PUBLIC / "specimens.zip", dictionary.output_zip(score.RELEASE / "pixels.zip", specimens)
    )
    files = {
        str(p.relative_to(score.PUBLIC)): a.hashfile(p)
        for p in score.PUBLIC.rglob("*")
        if p.is_file() and p.name != "result.json"
    }
    a.save(
        score.PUBLIC / "result.json",
        a.encode(
            dict(
                freeze_sha256=seal,
                ballots=hashes,
                readers=results,
                unique_cards=len(unique),
                agreement=agrees,
                primary_gate=results["primary"]["passed"],
                specimen_pngs=specimens,
                files=files,
            )
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["mask", "join"])
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--reservation-sha256", required=True)
    p.add_argument("--primary-sha256")
    p.add_argument("--secondary-sha256")
    args = p.parse_args()
    if args.stage == "join" and not (args.primary_sha256 and args.secondary_sha256):
        p.error("Both external ballot seals are required")
    cases, pixels, _, res = score.authenticated(args.freeze_sha256, args.reservation_sha256)
    if args.stage == "mask":
        refs, readings = score.reference_rows(cases, pixels, args.freeze_sha256)
        send_packets(cases, pixels, res, refs, readings, args.freeze_sha256)
    else:
        join(
            cases,
            pixels,
            res,
            args.freeze_sha256,
            dict(primary=args.primary_sha256, secondary=args.secondary_sha256),
        )


if __name__ == "__main__":
    main()
