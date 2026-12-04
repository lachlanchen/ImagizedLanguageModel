"""Join two sealed masked quotation-reading ballots to the original free answers."""

import argparse
from collections import Counter
from itertools import combinations
from zipfile import ZipFile

from scripts.assess_shuowen_context import (
    FREE_CONTEXT,
    NATIVE,
    OUT,
    PRIVATE,
    REVIEW,
    ROLES,
    SPLITS,
    entries,
    pin,
)
from scripts.assess_visual_usage import encode, read, require, save
from scripts.score_classical_evidence import agreement
from scripts.score_visual_derivative import zipped_rows


def join(packet_pin, primary, secondary):
    require(
        pin(OUT / "packet_seal.json") == packet_pin and primary != secondary,
        "Invalid review seals",
    )
    seal = read(OUT / "packet_seal.json")
    rows = entries(PRIVATE / "keys/rows.jsonl.gz")
    require(
        pin(PRIVATE / "keys/rows.jsonl.gz") == seal["rows"], "Changed reference join"
    )
    exact = {r["id"]: r for r in entries(OUT / "exact.jsonl.gz")}
    require(
        pin(OUT / "exact.jsonl.gz")
        == read(OUT / "numerical.json")["files"]["exact.jsonl.gz"],
        "Detached exact records",
    )
    by_source = {r["source"]: r for r in rows}
    require(len(rows) == len(by_source) == 32, "Wrong free panel size")
    labels = {}
    reviewers = {}
    ledger = []
    examples = {}
    for role, ballot_sha in zip(ROLES, (primary, secondary), strict=True):
        folder = PRIVATE / role
        require(
            pin(folder / "ballot.json") == ballot_sha
            and pin(folder / "packet.json") == seal["reviewers"][role]["packet"]
            and pin(folder / "crops.zip") == seal["reviewers"][role]["crops"],
            "Changed reader file",
        )
        packet = read(folder / "packet.json")
        ballot = read(folder / "ballot.json")
        require(
            ballot["packet_sha256"] == pin(folder / "packet.json")
            and ballot["familiarity"]
            and ballot["reviewer"],
            "Detached ballot",
        )
        votes = {}
        require(
            len(set(v["id"] for v in ballot["votes"]))
            == len(packet["cards"])
            == len(ballot["votes"]),
            "Invalid card count",
        )
        lookup = {v["id"]: v for v in ballot["votes"]}
        for c in packet["cards"]:
            r = by_source[c["source"]]
            key = r["id"], c["answer"], c["answer_png"]
            v = lookup[c["id"]]
            require(
                all(r[k] == c[k] for k in FREE_CONTEXT)
                and key not in votes
                and v["fidelity"] in ("whole", "partial", "none")
                and v["reason"].strip()
                and isinstance(v["uncertain"], bool),
                "Invalid masked reading",
            )
            votes[key] = v
        labels[role] = {key: v["fidelity"] for key, v in votes.items()}
        splits = {}
        for split in SPLITS:
            block = [r for r in rows if r["split"] == split]
            scored = []
            for r in block:
                arms = {}
                for a in REVIEW:
                    o = r["arms"][a]
                    v = votes[r["id"], o["gloss"], o["png"]]
                    rec = {
                        k: r[k]
                        for k in (
                            "id",
                            "ordinal",
                            "group",
                            "source",
                            "split",
                            "context",
                            "target_png",
                            "head",
                            "opening",
                        )
                    }
                    rec.update(
                        reviewer=role,
                        arm=a,
                        **o,
                        card=v["id"],
                        fidelity=v["fidelity"],
                        stopped_whole=bool(o["gloss"])
                        and o["stop"] == "complete"
                        and v["fidelity"] == "whole",
                        uncertain=v["uncertain"],
                        reason=v["reason"],
                        wording_seen_in_fit=exact[r["id"]]["arms"][a]["wording_seen"],
                    )
                    arms[a] = rec
                    ledger.append(rec)
                scored.append(arms)
            totals = {}
            for a in REVIEW:
                answers = [v[a] for v in scored]
                totals[a] = dict(
                    n=len(answers),
                    visible=Counter(v["fidelity"] for v in answers),
                    stopped_whole=sum(v["stopped_whole"] for v in answers),
                    uncertain=sum(v["uncertain"] for v in answers),
                    novel_whole=sum(
                        v["stopped_whole"] and not v["wording_seen_in_fit"]
                        for v in answers
                    ),
                )
            contrasts = {}
            for a, b in combinations(REVIEW, 2):
                key = a + "__" + b
                cells = Counter(
                    (v[a]["stopped_whole"], v[b]["stopped_whole"]) for v in scored
                )
                contrasts[key] = dict(
                    both=cells[True, True],
                    gain=cells[True, False],
                    loss=cells[False, True],
                    neither=cells[False, False],
                )
                if a == "ordered":
                    for name, x, y in (("gain", True, False), ("loss", False, True)):
                        sample = next(
                            (
                                v
                                for v in scored
                                if (v[a]["stopped_whole"], v[b]["stopped_whole"])
                                == (x, y)
                            ),
                            None,
                        )
                        examples[f"{role}/{split}/{name}_vs_{b}"] = (
                            None if sample is None else [sample[a], sample[b]]
                        )
            splits[split] = dict(totals=totals, contrasts=contrasts)
        reviewers[role] = dict(
            ballot=ballot_sha, familiarity=ballot["familiarity"], splits=splits
        )
        save(OUT / (role + ".ballot.json"), (folder / "ballot.json").read_bytes())
    require(
        labels["primary"].keys() == labels["secondary"].keys(),
        "Readers received different evidence",
    )
    agree = {}
    for split in (*SPLITS, "all"):
        keys = [
            k
            for k in labels["primary"]
            if split == "all" or exact[k[0]]["split"] == split
        ]
        pairs = [(labels["primary"][k], labels["secondary"][k]) for k in keys]
        agree[split] = agreement(pairs) | dict(
            whole_agree=sum((a == "whole") == (b == "whole") for a, b in pairs)
        )
    with ZipFile(PRIVATE / "primary/crops.zip") as archive:
        for pair in examples.values():
            for rec in pair or []:
                for label, ext in (
                    ("source", ".jpg"),
                    ("context", ".png"),
                    ("target_png", ".png"),
                    ("png", ".png"),
                ):
                    if rec[label]:
                        member = rec[label] + ext
                        save(OUT / "specimens" / member, archive.read(member))
    save(OUT / "judgments.jsonl.gz", zipped_rows(ledger))
    save(OUT / "examples.json", encode(examples))
    bound = {
        str(p.relative_to(OUT)): pin(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.name != "result.json"
    }
    result = dict(
        native=seal["native"],
        primary_paired_gate=read(OUT / "numerical.json")["passes"],
        reviewers=reviewers,
        agreement=agree,
        files=bound,
    )
    save(OUT / "result.json", encode(result))
    print(pin(OUT / "result.json"), agree)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("packet", "primary", "secondary"):
        parser.add_argument(field)
    args = parser.parse_args()
    join(args.packet, args.primary, args.secondary)
