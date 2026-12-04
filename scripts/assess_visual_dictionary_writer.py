"""Authenticate the five native dictionary conditions and score the fixed DEV panel."""

import argparse
from collections import Counter
import gzip
import io
import json
import secrets
from zipfile import ZipFile, ZipInfo

import numpy as np

from scripts import assess_visual_cue_writer as cue
from scripts import assess_visual_usage as audit
from scripts import assess_visual_usage_planner as planner
from scripts import reserve_visual_dictionary_assessment as reservation
from scripts.etym import prepare_kaikki_chinese_senses as data
from scripts.etym import visual_usage_lexicon as lexicon
from scripts.score_classical_evidence import agreement

PUBLIC = reservation.OUT
PRIVATE = audit.ROOT / "artifacts/visual_dictionary_assessment"
GEN = reservation.EVIDENCE / "visual_dictionary_writer"
RESERVED = "c79c40baa9ab78bad4269e706efc5b7e8e9c00987d0eb63afced6e655a50100a"
PREP = "becc6375fcfcd72ca46a350fa9fc18ff1c9ec80e27db0db8f80e5b7f9be07609"
EXTRA = "52bb74b4f335f0e04c7b95adfe17723504951461d9654b16be735e0cd1c6d1b4"
ARMS = ("broad", "repeated", "retrieval", "prior", "exchanged")
FIELDS = ("specific", "complete", "grammatical", "unsupported", "fidelity", "partial_cue", "ambiguous")
READERS = ("primary", "secondary")


def inventories(wanted):
    """Join only predicted surfaces to physical TRAIN labels, independently of arm flags."""
    planner.pin(lexicon.PREP, PREP)
    metadata = audit.read(lexicon.PREP)
    planner.pin(lexicon.EXTRA, EXTRA)
    audit.require(metadata["extra_sha256"] == EXTRA, "Supplement digest mismatch")
    for path in (lexicon.OLD, lexicon.CHARS):
        planner.pin(path, metadata["original_files"][path.name])
    keys = audit.read(lexicon.CHARS)
    seen = {seq for row in data.train() if (seq := row["gloss"]) in wanted}
    repeat = set(seen)
    broad = set()
    for target, rows, count in (
        (repeat, lexicon.old_rows(), 27583),
        (broad, lexicon.read_rows(lexicon.EXTRA), 130590),
    ):
        num = 0
        for row in rows:
            seq = data.encode(row["gloss"], keys)
            if seq in wanted:
                target.add(seq)
            num += 1
        audit.require(num == count, "Dictionary link count changed")
    return {"usage": seen, "repeated": repeat, "broad": broad | repeat}


def verify(seal):
    planner.pin(PUBLIC / "reservation.json", RESERVED)
    roster = audit.read(PUBLIC / "reservation.json")
    planner.pin(reservation.PROTOCOL, roster["protocol_sha256"])
    planner.pin(data.RECEIPT, roster["preparation_sha256"])
    source_path = planner.PUBLIC / "inputs.json"
    planner.pin(source_path, roster["inputs_sha256"])
    source = audit.read(source_path)["cases"]
    cases = cue.archive(GEN, seal)
    pixels = audit.read_pixels(GEN / "pixels.zip")
    old = cue.archive(planner.GEN, cue.OLD_SEAL)
    wanted = {pixels[f["png"]] for c in cases for q in c["examples"] for f in q["arms"].values()}
    banks = inventories(wanted)
    audit.require(len(cases) == len(source) == len(old) == 204, "Incorrect DEV cohort")
    for case, orig, prior in zip(cases, source, old, strict=True):
        audit.require(
            case["id"] == orig["id"] == prior["id"]
            and case["head"] == orig["head"] == prior["head"]
            and case["head"] in pixels
            and len(case["examples"]) == 2,
            "Source head mismatch",
        )
        for j, (q, src, oldq) in enumerate(
            zip(case["examples"], orig["examples"], prior["examples"], strict=True)
        ):
            audit.require(
                q["id"] == src["id"] == oldq["id"]
                and q["png"] == src["png"] == oldq["png"]
                and q["png"] in pixels
                and q["arms"].keys() == set(ARMS),
                "Usage or arm mismatch",
            )
            for arm, f in q["arms"].items():
                seq = pixels[f["png"]]
                bank = {"exchanged": "broad", "prior": "usage", "retrieval": "usage"}.get(arm, arm)
                audit.require(
                    f["length"] == len(seq)
                    and f["stop"] in {"eos", "cap"}
                    and f["verbatim_train"] == (seq in banks[bank]),
                    "Invalid emitted record",
                )
                if arm != "retrieval":
                    audit.require(
                        len(seq) <= 192 and (f["stop"] != "cap" or len(seq) == 192),
                        "Invalid 192-event cap",
                    )
                if arm in {"prior", "retrieval"}:
                    audit.require(
                        all(
                            f[k] == oldq["arms"][arm][k]
                            for k in ("png", "stop", "length", "verbatim_train")
                        ),
                        "Archived control changed",
                    )
                if arm == "exchanged":
                    donor = case["examples"][1 - j]
                    audit.require(
                        f["donor_id"] == donor["id"]
                        and all(
                            f[k] == donor["arms"]["broad"][k]
                            for k in ("png", "length", "stop", "verbatim_train")
                        ),
                        "Exchange is not the mate's broad answer",
                    )
    return cases, pixels, roster, banks


def output_zip(source, members):
    dest = io.BytesIO()
    with ZipFile(source) as original, ZipFile(dest, "w") as result:
        for name, digest in sorted(members.items()):
            result.writestr(ZipInfo(name), original.read(digest + ".png"))
    return dest.getvalue()


def packets(cases, pixels, roster, seal):
    readings, texts = planner.reading_sources(cases, pixels)
    opaque = set()
    for role in READERS:
        key_dir = PRIVATE / "keys"
        path = key_dir / (role + ".seed")
        if not path.exists():
            audit.save(path, secrets.token_bytes(32))
            path.chmod(0o600)
        cards, key, members = cue.build_cards(cases, pixels, roster, texts, readings, path.read_bytes())
        audit.require(not opaque.intersection(key), "Overlapping opaque IDs")
        opaque.update(key)
        folder = PRIVATE / role
        audit.save(
            folder / "images.zip", output_zip(GEN / "pixels.zip", {h + ".png": h for h in members})
        )
        packet = {
            "cards": cards,
            "rubric": planner.RUBRIC,
            "attribution": cue.masked.LICENSE,
            "images_sha256": audit.hashfile(folder / "images.zip"),
        }
        audit.save(folder / "packet.json", audit.encode(packet))
        digest = audit.hashfile(folder / "packet.json")
        audit.save(
            key_dir / (role + ".json"),
            audit.encode({"mapping": key, "packet_sha256": digest, "freeze": seal}),
        )
        print(role, len(cards), digest)


def exact(cases, pixels, banks, seal):
    ledger = []
    for c, source, refs in zip(cases, data.dev_sources(), data.dev_refs(), strict=True):
        audit.require(c["id"] == source["id"] == refs["id"], "Definition attachment order mismatch")
        pair = []
        audit.require(
            sorted(refs["targets"]) == [0, 1] and len(source["candidates"]) == 2,
            "Invalid reference pair",
        )
        for q, example, target in zip(c["examples"], source["examples"], refs["targets"], strict=True):
            audit.require(q["id"] == example["id"], "Example order mismatch")
            gold = tuple(source["candidates"][target]["keys"])
            arms = {}
            for arm, f in q["arms"].items():
                seq = pixels[f["png"]]
                arms[arm] = {
                    "png": f["png"],
                    "length": len(seq),
                    "stop": f["stop"],
                    "train": f["verbatim_train"],
                    "membership": {name: seq in bank for name, bank in banks.items()},
                    "exact": bool(seq) and seq == gold and f["stop"] == "eos",
                }
            pair.append({"id": q["id"], "target": target, "arms": arms})
        ledger.append({"id": c["id"], "examples": pair})
    measures = {}
    for arm in ARMS:
        fs = [q["arms"][arm] for c in ledger for q in c["examples"]]
        measures[arm] = {
            "exact": sum(f["exact"] for f in fs),
            "both_exact": sum(all(q["arms"][arm]["exact"] for q in c["examples"]) for c in ledger),
            "exact_novel_arm": sum(f["exact"] and not f["train"] for f in fs),
            "exact_novel_broad": sum(f["exact"] and not f["membership"]["broad"] for f in fs),
            "novel_arm": sum(not f["train"] for f in fs),
            "outside_inventory": {name: sum(not f["membership"][name] for f in fs) for name in banks},
            "stops": dict(Counter(f["stop"] for f in fs)),
            "blank": sum(f["length"] == 0 for f in fs),
            "length": audit.lengths([f["length"] for f in fs]),
            "distinct_pngs": len({f["png"] for f in fs}),
            "distinct_native_strings": len({pixels[f["png"]] for f in fs}),
        }
    path = PUBLIC / "exact.jsonl.gz"
    audit.save(
        path,
        gzip.compress(
            b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in ledger), mtime=0
        ),
    )
    audit.save(
        PUBLIC / "exact.json",
        audit.encode(
            {
                "freeze": seal,
                "ledger_sha256": audit.hashfile(path),
                "heads": len(ledger),
                "usages": 2 * len(ledger),
                "arms": measures,
            }
        ),
    )


def read_ballot(role, seal, ballot_sha, cases, pixels):
    folder = PRIVATE / role
    key = audit.read(PRIVATE / "keys" / (role + ".json"))
    planner.pin(folder / "packet.json", key["packet_sha256"])
    packet = audit.read(folder / "packet.json")
    planner.pin(folder / "images.zip", packet["images_sha256"])
    planner.pin(folder / "ballot.json", ballot_sha)
    ballot = audit.read(folder / "ballot.json")
    votes = {v["id"]: v for v in ballot["votes"]}
    audit.require(
        key["freeze"] == seal
        and ballot["packet_sha256"] == key["packet_sha256"]
        and ballot["reviewer"]
        and ballot["familiarity"]
        and len(votes) == len(ballot["votes"]) == len(packet["cards"])
        and votes.keys() == key["mapping"].keys() == {c["id"] for c in packet["cards"]},
        "Wrong ballot or card IDs",
    )
    queries = {(c["id"], q["id"]): (c, q) for c in cases for q in c["examples"]}
    out = {}
    for card in packet["cards"]:
        v = votes[card["id"]]
        planner.check_vote(v, card)
        m = key["mapping"][card["id"]]
        c, q = queries[m["head_id"], m["example_id"]]
        audit.require(
            card["head_png"] == c["head"] and card["example_png"] == q["png"], "Masked source mismatch"
        )
        for arm in m["arms"]:
            k = c["id"], q["id"], arm
            audit.require(
                k not in out and pixels[q["arms"][arm]["png"]] == pixels[card["answer_png"]],
                "Masked answer mismatch",
            )
            out[k] = v
    return out


def semantic(panel, votes, pixels, banks):
    flags, summary, joined = {}, {}, []
    for arm in ARMS:
        scores, counts = [], Counter()
        for c in panel:
            pair = []
            for q in c["examples"]:
                f = q["arms"][arm]
                v = votes[c["id"], q["id"], arm]
                seq = pixels[f["png"]]
                visible = bool(seq) and planner.visible_whole(v)
                ok = visible and f["stop"] == "eos"
                for field in FIELDS:
                    counts[field + "_" + v[field]] += 1
                counts["visible_whole"] += visible
                counts["whole_train_verbatim"] += ok and f["verbatim_train"]
                counts["whole_outside_broad"] += ok and seq not in banks["broad"]
                counts["whole_outside_arm"] += ok and not f["verbatim_train"]
                pair.append(ok)
                joined.append(
                    {
                        "head_id": c["id"],
                        "example_id": q["id"],
                        "arm": arm,
                        "png": f["png"],
                        "stop": f["stop"],
                        "vote_id": v["id"],
                        "visible_whole": visible,
                        "whole": ok,
                    }
                )
            scores.append(pair)
        flags[arm] = np.asarray(scores, dtype=bool)
        summary[arm] = {
            "counts": counts,
            "whole": int(flags[arm].sum()),
            "both": int(flags[arm].all(1).sum()),
        }
    n = len(panel)
    draws = np.random.Generator(np.random.PCG64(71239)).integers(n, size=(10000, n), dtype=np.int32)
    baseline = flags["broad"]
    contrasts, picks = {}, {}
    for arm in ARMS[1:]:
        control = flags[arm]
        gain, loss = baseline & ~control, ~baseline & control
        contrasts[arm] = audit.paired(baseline, control, draws) | {
            "usage_gains": int(gain.sum()),
            "usage_losses": int(loss.sum()),
            "usage_both": int((baseline & control).sum()),
            "usage_neither": int((~baseline & ~control).sum()),
        }
        if arm in {"repeated", "retrieval"}:
            for label, mask in (("gain", gain), ("loss", loss)):
                positions = np.argwhere(mask)
                selected = None
                if len(positions):
                    i, j = positions[0]
                    selected = {"head_id": panel[i]["id"], "example_id": panel[i]["examples"][j]["id"]}
                picks[f"first_{label}_vs_{arm}"] = selected
    passed = all(
        contrasts[k]["usage_gains"] > contrasts[k]["usage_losses"]
        for k in ("repeated", "retrieval", "exchanged")
    )
    return {
        "heads": n,
        "arms": summary,
        "paired": contrasts,
        "specimens": picks,
        "passed": passed,
    }, joined


def join(cases, pixels, roster, banks, seal, hashes):
    exact_result = audit.read(PUBLIC / "exact.json")
    audit.require(exact_result["freeze"] == seal, "Exact score belongs to a different release")
    planner.pin(PUBLIC / "exact.jsonl.gz", exact_result["ledger_sha256"])
    selected = {r["id"] for r in roster["panel"]}
    panel = [c for c in cases if c["id"] in selected]
    expected = {(c["id"], q["id"], arm) for c in panel for q in c["examples"] for arm in ARMS}
    votes = {role: read_ballot(role, seal, hashes[role], cases, pixels) for role in READERS}
    audit.require(
        len(expected) == 320 and all(v.keys() == expected for v in votes.values()),
        "Incomplete mapped panel",
    )
    audit.require(hashes["primary"] != hashes["secondary"], "Ballots must be independently sealed")
    results = {}
    for role in READERS:
        results[role], rows = semantic(panel, votes[role], pixels, banks)
        dest = PUBLIC / "review" / role
        audit.save(dest / "joined.json", audit.encode(rows))
        for name in ("packet.json", "images.zip", "ballot.json"):
            audit.save(dest / name, (PRIVATE / role / name).read_bytes())
        audit.save(dest / "mapping.json", (PRIVATE / "keys" / (role + ".json")).read_bytes())
    unique = {}
    for c in panel:
        for q in c["examples"]:
            for arm in ARMS:
                unique[c["id"], q["id"], pixels[q["arms"][arm]["png"]]] = c["id"], q["id"], arm
    pairs = [(votes["primary"][k], votes["secondary"][k]) for k in unique.values()]
    agreement_by_field = {
        field: agreement([(v[field], w[field]) for v, w in pairs]) for field in FIELDS
    }
    agreement_by_field["visible_whole"] = agreement(
        [
            (bool(surface) and planner.visible_whole(v), bool(surface) and planner.visible_whole(w))
            for (_, _, surface), (v, w) in zip(unique, pairs, strict=True)
        ]
    )
    members = {}
    by_head = {c["id"]: c for c in panel}
    for name, pick in results["primary"]["specimens"].items():
        if pick:
            c = by_head[pick["head_id"]]
            members[name + "/head.png"] = c["head"]
            for i, q in enumerate(c["examples"]):
                members[f"{name}/usage_{i}.png"] = q["png"]
                for arm, f in q["arms"].items():
                    members[f"{name}/usage_{i}_{arm}.png"] = f["png"]
    audit.save(PUBLIC / "specimens.zip", output_zip(GEN / "pixels.zip", members))
    files = {
        str(p.relative_to(PUBLIC)): audit.hashfile(p)
        for p in PUBLIC.rglob("*")
        if p.is_file() and p.name != "result.json"
    }
    audit.save(
        PUBLIC / "result.json",
        audit.encode(
            {
                "freeze": seal,
                "ballots": hashes,
                "readers": results,
                "agreement_unique_cards": agreement_by_field,
                "unique_cards": len(unique),
                "specimen_pngs": members,
                "passed": results["primary"]["passed"],
                "files": files,
            }
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("mask", "exact", "join"))
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--primary-sha256")
    p.add_argument("--secondary-sha256")
    args = p.parse_args()
    if args.stage == "join" and not (args.primary_sha256 and args.secondary_sha256):
        p.error("Both externally supplied ballot seals are required")
    cases, pixels, roster, banks = verify(args.freeze_sha256)
    if args.stage == "mask":
        packets(cases, pixels, roster, args.freeze_sha256)
    elif args.stage == "exact":
        exact(cases, pixels, banks, args.freeze_sha256)
    else:
        join(
            cases,
            pixels,
            roster,
            banks,
            args.freeze_sha256,
            {"primary": args.primary_sha256, "secondary": args.secondary_sha256},
        )


if __name__ == "__main__":
    main()
