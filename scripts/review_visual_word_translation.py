"""Mask frozen external translations and join two independently sealed ballots."""

import argparse
from collections import Counter, defaultdict
import json
import secrets

import numpy as np

from scripts import assess_visual_usage as a
from scripts import reserve_visual_word_translation as reg
from scripts import score_visual_word_translation as score
from scripts.assess_visual_dictionary_writer import output_zip
from scripts.review_visual_sentence_translation import (
    FIELDS,
    ROLES,
    RUBRIC,
    table,
    visible,
)
from scripts.review_visual_usage import h, RATINGS
from scripts.score_visual_sentence_translation import CHAR_SHA
from scripts.score_classical_evidence import agreement

PRIVATE = reg.ROOT / "artifacts/visual_word_translation_assessment"


def pack(panel, pixels, source_text, readings, seed):
    cards, key = [], {}
    for case in panel:
        a.verify_text(source_text[case["id"]], pixels[case["source"]], readings)
        groups = defaultdict(list)
        for arm in score.ARMS:
            groups[pixels[case["arms"][arm]["png"]]].append(arm)
        for seq, arms in groups.items():
            address = case["arms"][arms[0]]["png"]
            opaque = h(seed, case["id"], address)
            cards.append(
                dict(
                    id=opaque,
                    source=source_text[case["id"]],
                    source_png=case["source"],
                    answer=a.readback(seq, readings),
                    answer_png=address,
                )
            )
            a.require(opaque not in key, "Duplicate card ID")
            key[opaque] = dict(source_id=case["id"], arms=arms)
    return sorted(cards, key=lambda c: c["id"]), key


def mask(panel, pixels, roster, seal):
    from scripts.etym import visual_translation_partition as old

    text = {r["id"]: r["source_text"] for r in roster}
    full_chars = json.loads(score.checked(old.corpus.OUT / "characters.json", CHAR_SHA))
    new_chars, _, _ = old.corpus.data.charset_bank(
        "".join(text[c["id"]] for c in panel)
    )
    for ch, tile in new_chars.items():
        a.require(
            full_chars.setdefault(ch, tile) == tile,
            "Different glyph in source readback",
        )
    readings = defaultdict(list)
    for ch, tile in sorted(full_chars.items()):
        readings[tile].append(ch)
    disjoint = set()
    for role in ROLES:
        folder = PRIVATE / role
        seedfile = PRIVATE / "keys" / (role + ".seed")
        if not seedfile.exists():
            a.save(seedfile, secrets.token_bytes(32))
            seedfile.chmod(0o600)
        cards, key = pack(panel, pixels, text, readings, seedfile.read_bytes())
        a.require(disjoint.isdisjoint(key), "Reader masks overlap")
        disjoint.update(key)
        members = {
            c[k] + ".png": c[k] for c in cards for k in ("answer_png", "source_png")
        }
        a.save(
            folder / "images.zip", output_zip(score.archive_path("external"), members)
        )
        packet = dict(
            cards=cards,
            rubric=RUBRIC,
            images_sha256=a.hashfile(folder / "images.zip"),
            attribution="Chinese sources are credited by their original release. English replies are anonymous.",
        )
        a.save(folder / "packet.json", a.encode(packet))
        digest = a.hashfile(folder / "packet.json")
        a.save(
            seedfile.with_suffix(".json"),
            a.encode(dict(mapping=key, packet_sha256=digest, freeze_sha256=seal)),
        )
        print(role, len(cards), digest)


def read_ballot(panel, pixels, role, seal, digest):
    folder = PRIVATE / role
    ballot = json.loads(score.checked(folder / "ballot.json", digest))
    key = a.read(PRIVATE / "keys" / (role + ".json"))
    packet = json.loads(score.checked(folder / "packet.json", key["packet_sha256"]))
    score.pin(folder / "images.zip", packet["images_sha256"])
    a.require(
        ballot["reviewer"]
        and ballot["familiarity"]
        and ballot["packet_sha256"] == key["packet_sha256"]
        and seal == key["freeze_sha256"],
        "Ballot or packet binding failed",
    )
    votes = {v["id"]: v for v in ballot["votes"]}
    mapping = key["mapping"]
    a.require(
        len(votes) == len(ballot["votes"]) == len(packet["cards"])
        and votes.keys() == mapping.keys() == {c["id"] for c in packet["cards"]},
        "Ballot ID mismatch",
    )
    src = {case["id"]: case for case in panel}
    joined = {}
    for card in packet["cards"]:
        v = votes[card["id"]]
        m = mapping[card["id"]]
        c = src[m["source_id"]]
        a.require(
            card["source_png"] == c["source"]
            and v["sense_zh"].strip()
            and v["reason"].strip()
            and v["cue"]
            and v["cue"] in card["source"],
            "Source or explanation missing",
        )
        a.require(
            v["fidelity"] in RATINGS
            and all(
                v[k] in ("yes", "no")
                for k in ("complete", "grammatical", "specific", "partial", "ambiguous")
            )
            and all(
                v[k] in ("yes", "no", "indeterminate")
                for k in ("unsupported", "omission")
            ),
            "Invalid vote",
        )
        for arm in m["arms"]:
            index = c["id"], arm
            a.require(
                index not in joined
                and pixels[c["arms"][arm]["png"]] == pixels[card["answer_png"]],
                "Mapped answer differs from visible ink",
            )
            joined[index] = v
    a.require(len(joined) == len(panel) * len(score.ARMS), "Incomplete ballot join")
    return joined


def summarize(panel, votes):
    rng = np.random.Generator(np.random.PCG64(20261207))
    draws = rng.integers(len(panel), size=(10000, len(panel)))
    ledger, states, arms = [], {}, {}
    for arm in score.ARMS:
        whole = []
        counts = defaultdict(Counter)
        for c in panel:
            v = votes[c["id"], arm]
            f = c["arms"][arm]
            ok = bool(f["length"]) and visible(v)
            stopped = ok and f["stop"] == "eos"
            whole.append(stopped)
            ledger.append(
                dict(
                    id=c["id"],
                    domain=c["domain"],
                    arm=arm,
                    png=f["png"],
                    stop=f["stop"],
                    vote_id=v["id"],
                    whole=stopped,
                    visible_whole=ok,
                )
            )
            for group in (c["domain"], "all"):
                d = counts[group]
                d["sources"] += 1
                d["stopped_whole"] += stopped
                d["visible_whole"] += ok
                for k in FIELDS:
                    d[k + "_" + v[k]] += 1
        states[arm] = np.asarray(whole)
        arms[arm] = counts
    paired, first = {}, {}
    for control in score.ARMS[1:]:
        left, right = states["four_step"], states[control]
        diff = left.astype(float) - right
        domains = np.array([c["domain"] for c in panel])
        by_domain = {
            dom: table(left[domains == dom], right[domains == dom])
            for dom in sorted(set(domains))
        }
        paired[control] = dict(
            all=table(left, right),
            domains=by_domain,
            ci95=np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
        for name, match in (("gain", left & ~right), ("loss", right & ~left)):
            first[f"first_{name}_vs_{control}"] = next(
                (c["id"] for c, ok in zip(panel, match, strict=True) if ok), None
            )
    passed = all(
        p["all"]["gains"] > p["all"]["losses"]
        for control, p in paired.items()
        if control != "permuted_ink"
    )
    return dict(arms=arms, paired=paired, first=first, passed=passed), ledger


def join(panel, pixels, seal, seals):
    votes = {
        role: read_ballot(panel, pixels, role, seal, seals[role]) for role in ROLES
    }
    a.require(
        {v["id"] for v in votes["primary"].values()}.isdisjoint(
            v["id"] for v in votes["secondary"].values()
        )
        and len(set(seals.values())) == 2,
        "Ballots overlap",
    )
    distinct = {
        (c["id"], pixels[f["png"]]): (c["id"], arm)
        for c in panel
        for arm, f in c["arms"].items()
    }
    pairs = [(votes["primary"][i], votes["secondary"][i]) for i in distinct.values()]
    agree = {k: agreement([(v[k], w[k]) for v, w in pairs]) for k in FIELDS}
    agree["visible_whole"] = agreement(
        [
            (bool(seq) and visible(v), bool(seq) and visible(w))
            for (_, seq), (v, w) in zip(distinct, pairs, strict=True)
        ]
    )
    readers = {}
    for role in ROLES:
        stats, ledger = summarize(panel, votes[role])
        readers[role] = stats
        dest = reg.PUBLIC / "review" / role
        for name in ("packet.json", "images.zip", "ballot.json"):
            a.save(dest / name, (PRIVATE / role / name).read_bytes())
        a.save(
            dest / "mapping.json", (PRIVATE / "keys" / (role + ".json")).read_bytes()
        )
        a.save(dest / "joined.json", a.encode(ledger))
    specimens = {}
    by_id = {c["id"]: c for c in panel}
    for name, ident in readers["primary"]["first"].items():
        if ident is not None:
            c = by_id[ident]
            specimens[name + "/source.png"] = c["source"]
            specimens.update(
                {name + "/" + k + ".png": f["png"] for k, f in c["arms"].items()}
            )
    a.save(
        reg.PUBLIC / "specimens.zip",
        output_zip(score.archive_path("external"), specimens),
    )
    relevant = list((reg.PUBLIC / "review").rglob("*")) + [
        reg.PUBLIC / name for name in ("specimens.zip", "reservation.json")
    ]
    files = {
        str(p.relative_to(reg.PUBLIC)): a.hashfile(p) for p in relevant if p.is_file()
    }
    a.save(
        reg.PUBLIC / "meaning.json",
        a.encode(
            dict(
                freeze_sha256=seal,
                ballots=seals,
                readers=readers,
                primary_gate=readers["primary"]["passed"],
                unique_cards=len(distinct),
                agreement=agree,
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
    batches, res = score.load_release(args.freeze_sha256, args.reservation_sha256)
    cases, pixels, roster = batches["external"]
    ids = {r["id"] for r in res["panel"]}
    panel = [c for c in cases if c["id"] in ids]
    a.require(len(panel) == len(ids) == 32, "Wrong panel size")
    if args.stage == "mask":
        mask(panel, pixels, roster, args.freeze_sha256)
    else:
        if not args.primary_sha256 or not args.secondary_sha256:
            p.error("Two ballot seals are required")
        join(
            panel,
            pixels,
            args.freeze_sha256,
            dict(primary=args.primary_sha256, secondary=args.secondary_sha256),
        )


if __name__ == "__main__":
    main()
