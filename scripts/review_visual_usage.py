"""Prepare the two masked Kaikki reviews and join them only after both ballots seal."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import hmac
import io
import json
from pathlib import Path
import secrets
from zipfile import ZipFile, ZipInfo

from scripts import assess_visual_usage as scores

PRIVATE = scores.ROOT / "artifacts/visual_usage_assessment"
RATINGS = ("supported", "possible", "incompatible", "unreadable")
LICENSE = "Adapted from Chinese entries by English Wiktionary contributors via Kaikki, CC BY-SA 4.0."
INSTRUCTIONS = {
    "F": "Read the pictured Chinese headword, its single Chinese example and an anonymous English answer. "
    "Judge whether this English answer gives the sense that the headword has in that example. "
    "Consider all visible text, including any unrelated or unsupported addition. "
    "For each card return id, cue (exact Chinese span from the example; empty if none), "
    "sense_zh (your own explanation in Chinese), fidelity (supported/possible/incompatible/unreadable), "
    "complete_specific (yes/no; a standalone, sufficiently specific English dictionary gloss), "
    "unsupported (yes/no/indeterminate), ambiguity (yes/no), and reason. "
    "A blank answer or incomprehensible repetition cannot give a complete supported sense. "
    "No companion usage or options are given. Seal this ballot before viewing any candidate lists.",
    "C": "Read the pictured Chinese headword and its one usage sentence. For each candidate gloss independently "
    "mark supported, possible, incompatible or unreadable. More than one can be supported, or none. "
    "Return id, cue (exact Chinese span from the example; empty if none), sense_zh (your explanation "
    "in Chinese), ambiguity (yes/no), reason (distinguish overlapping glosses, insufficient context, "
    "or reading uncertainty), and ratings (object from each opaque option ID to its judgment). "
    "Do not infer a forced pairing between usages. Disclose earlier access to the free gloss packet.",
}
COMMON = "Return a JSON object with packet_sha256, reviewer, familiarity and votes (one object per card)."


def h(seed, *parts):
    message = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return hmac.new(seed, message, hashlib.sha256).hexdigest()[:24]


def make_cards(phase, seed, cases, sources, pixels, readings):
    wanted = set(scores.sampled_ids(cases))
    cards, key, members = [], {}, set()
    for c, s in zip(cases, sources, strict=True):
        if c["id"] not in wanted:
            continue
        for i, (q, example) in enumerate(
            zip(c["examples"], s["examples"], strict=True)
        ):
            info = dict(
                headword=s["head_text"],
                head_png=c["head"],
                example=example["text"],
                example_png=q["png"],
            )
            members.update([c["head"], q["png"]])
            if phase == "F":
                group = defaultdict(list)
                arms = q["free"] | {
                    "exchange": c["examples"][1 - i]["free"]["conditioned"]
                }
                for a, out in arms.items():
                    group[pixels[out["png"]]].append(a)
                for surface, names in group.items():
                    png = arms[names[0]]["png"]
                    card = h(seed, phase, c["id"], q["id"], png)
                    cards.append(
                        dict(
                            id=card,
                            **info,
                            answer=scores.readback(surface, readings),
                            answer_png=png,
                        )
                    )
                    key[card] = dict(
                        head_id=c["id"], example_id=q["id"], position=i, arms=names
                    )
                    members.add(png)
            else:
                card = h(seed, phase, c["id"], q["id"])
                options = []
                positions = {}
                for j, (p, definition) in enumerate(
                    zip(c["candidates"], s["candidates"], strict=True)
                ):
                    tag = h(seed, "option", card, p["png"])
                    options.append(dict(id=tag, png=p["png"], text=definition["text"]))
                    positions[tag] = j
                    members.add(p["png"])
                cards.append(
                    dict(
                        id=card, **info, options=sorted(options, key=lambda v: v["id"])
                    )
                )
                key[card] = dict(
                    head_id=c["id"], example_id=q["id"], position=i, positions=positions
                )
    scores.require(len(cards) == len(key), "Duplicate anonymous card")
    return sorted(cards, key=lambda c: c["id"]), key, members


def prepare(phase, gen, root, freeze_sha, first_sha=None):
    if phase == "C":
        scores.require(
            first_sha, "Seal the free ballot before preparing the candidate stage"
        )
        load_votes("F", root, first_sha, freeze_sha)
    cases, src, pixels, readings = scores.authenticate(gen, freeze_sha)
    local = root / "keys"
    local.mkdir(parents=True, exist_ok=True)
    seed_path = local / (phase + ".seed")
    if not seed_path.exists():
        with seed_path.open("xb") as f:
            f.write(secrets.token_bytes(32))
        seed_path.chmod(0o600)
    cards, key, members = make_cards(
        phase, seed_path.read_bytes(), cases, src, pixels, readings
    )
    folder = root / phase
    payload = io.BytesIO()
    with ZipFile(gen / "pixels.zip") as original, ZipFile(payload, "w") as archive:
        for digest in sorted(members):
            name = digest + ".png"
            archive.writestr(ZipInfo(name), original.read(name))
    scores.save(folder / "pixels.zip", payload.getvalue())
    packet = dict(
        phase=phase,
        rubric=INSTRUCTIONS[phase] + " " + COMMON,
        license=LICENSE,
        images_sha256=scores.hashfile(folder / "pixels.zip"),
        cards=cards,
    )
    scores.save(folder / "packet.json", scores.encode(packet))
    binding = dict(
        freeze_sha256=freeze_sha,
        packet_sha256=scores.hashfile(folder / "packet.json"),
        first_seal=first_sha,
        mapping=key,
    )
    scores.save(local / (phase + ".json"), scores.encode(binding))
    return binding["packet_sha256"], len(cards)


def load_votes(phase, root, ballot_sha, freeze_sha):
    folder = root / phase
    binding = scores.read(root / "keys" / (phase + ".json"))
    packet = scores.read(folder / "packet.json")
    scores.require(
        binding["freeze_sha256"] == freeze_sha
        and binding["packet_sha256"] == scores.hashfile(folder / "packet.json")
        and packet["images_sha256"] == scores.hashfile(folder / "pixels.zip"),
        "Review packet changed",
    )
    path = folder / "ballot.json"
    scores.require(
        scores.hashfile(path) == ballot_sha, "Ballot differs from reviewer seal"
    )
    ballot = scores.read(path)
    scores.require(
        binding["packet_sha256"] == ballot["packet_sha256"]
        and ballot["reviewer"]
        and ballot["familiarity"],
        "Missing reviewer or explicit packet binding",
    )
    votes = {v["id"]: v for v in ballot["votes"]}
    scores.require(
        len(votes) == len(ballot["votes"]) == len(packet["cards"])
        and votes.keys()
        == binding["mapping"].keys()
        == {c["id"] for c in packet["cards"]},
        "Incomplete ballot",
    )
    for c in packet["cards"]:
        v = votes[c["id"]]
        scores.require(
            v["sense_zh"].strip()
            and v["reason"].strip()
            and v["cue"] in c["example"]
            and v["ambiguity"] in ("yes", "no"),
            "Invalid cue or missing judgment on " + c["id"],
        )
        if phase == "F":
            scores.require(
                v["fidelity"] in RATINGS
                and v["complete_specific"] in ("yes", "no")
                and v["unsupported"] in ("yes", "no", "indeterminate"),
                "Invalid free vote",
            )
            scores.require(
                c["answer"] or v["complete_specific"] == "no", "Credited blank gloss"
            )
        else:
            scores.require(
                set(v["ratings"]) == {p["id"] for p in c["options"]}
                and set(v["ratings"].values()) <= set(RATINGS),
                "Invalid candidate votes",
            )
    return votes, binding, packet


def free_supported(v):
    return (
        v["fidelity"] == "supported"
        and v["complete_specific"] == "yes"
        and v["unsupported"] == "no"
    )


def reduce_votes(ledger, free_ballot, choice_ballot):
    vf, bf, _ = free_ballot
    vc, bc, _ = choice_ballot
    family_ids = scores.sampled_ids(ledger)
    free_by = {}
    for ident, entry in bf["mapping"].items():
        for arm in entry["arms"]:
            free_by[entry["head_id"], entry["position"], arm] = vf[ident]
    cand_by = {}
    for ident, entry in bc["mapping"].items():
        cand_by[entry["head_id"], entry["position"]] = (vc[ident], entry["positions"])
    expected = {(i, j) for i in family_ids for j in (0, 1)}
    scores.require(
        cand_by.keys() == expected
        and free_by.keys()
        == {(*k, a) for k in expected for a in (*scores.FREE, "exchange")},
        "Missing reserved head or extra votes",
    )
    joined = []
    for r in ledger:
        if r["id"] not in family_ids:
            continue
        for i, e in enumerate(r["examples"]):
            cv, map_ = cand_by[r["id"], i]
            ratings = {pos: cv["ratings"][tag] for tag, pos in map_.items()}
            free = {}
            for a, f in e["free"].items():
                vote = free_by[r["id"], i, a]
                full = free_supported(vote)
                free[a] = dict(
                    vote_id=vote["id"],
                    whole=full,
                    whole_eos=full and f["stop"] == "eos",
                    fidelity=vote["fidelity"],
                    complete_specific=vote["complete_specific"],
                    unsupported=vote["unsupported"],
                    ambiguous=vote["ambiguity"],
                    exact=f["exact"],
                    visually_exact=f["visually_exact"],
                    stop=f["stop"],
                )
            joined.append(
                dict(
                    id=r["id"],
                    example_id=e["id"],
                    position=i,
                    free=free,
                    candidate_vote=cv["id"],
                    attached=ratings[e["target"]],
                    target=e["target"],
                    candidate_ratings=ratings,
                    choices={a: ratings[index] for a, index in e["selected"].items()},
                    ambiguity=cv["ambiguity"],
                    num_supported=sum(x == "supported" for x in ratings.values()),
                )
            )
    summary = dict(
        headwords=len(family_ids),
        examples=len(joined),
        ambiguity_annotated=sum(r["ambiguity"] == "yes" for r in joined),
        number_supported=dict(Counter(r["num_supported"] for r in joined)),
        attached=dict(Counter(r["attached"] for r in joined)),
        attached_both_supported=sum(
            all(r["attached"] == "supported" for r in joined if r["id"] == i)
            for i in family_ids
        ),
    )
    for mode, arms in (
        ("choices", list(joined[0]["choices"])),
        ("free", list(joined[0]["free"])),
    ):
        stats = {}
        joint_heads = {}
        for a in arms:
            yes = {}
            counts = Counter()
            for r in joined:
                v = r[mode][a]
                if mode == "choices":
                    ok = v == "supported"
                    counts[v] += 1
                else:
                    ok = v["whole"]
                    counts["whole_eos"] += v["whole_eos"]
                    counts["supported_nonexact"] += ok and not v["exact"]
                    counts["supported_different_pixels"] += (
                        ok and not v["visually_exact"]
                    )
                    counts["unsupported_assertions"] += v["unsupported"] == "yes"
                    counts["possible"] += v["fidelity"] == "possible"
                    counts["unreadable"] += v["fidelity"] == "unreadable"
                yes.setdefault(r["id"], []).append(ok)
            stats[a] = dict(
                counts=counts,
                supported=sum(map(sum, yes.values())),
                both=sum(map(all, yes.values())),
            )
            joint_heads[a] = {i for i, flags in yes.items() if all(flags)}
        summary[mode] = stats
        main = "calibrated" if mode == "choices" else "conditioned"
        summary[mode + "_paired"] = {
            a: dict(
                gains=len(joint_heads[main] - heads),
                losses=len(heads - joint_heads[main]),
            )
            for a, heads in joint_heads.items()
            if a != main
        }
    return summary, joined


def join(root, dest, freeze_sha, first_sha, second_sha):
    raw = scores.read(dest / "score.json")
    scores.require(
        raw["freeze_sha256"] == freeze_sha
        and scores.hashfile(dest / "scores.jsonl.gz")
        == raw["files"]["scores.jsonl.gz"],
        "Exact score changed",
    )
    f = load_votes("F", root, first_sha, freeze_sha)
    c = load_votes("C", root, second_sha, freeze_sha)
    scores.require(
        c[1]["first_seal"] == first_sha and not (f[0].keys() & c[0].keys()),
        "Candidate phase did not follow the sealed free review",
    )
    with gzip.open(dest / "scores.jsonl.gz", "rt") as stream:
        ledger = [json.loads(line) for line in stream]
    result, rows = reduce_votes(ledger, f, c)
    directory = dest / "review"
    records = {}
    for phase in ("F", "C"):
        for name in ("packet.json", "pixels.zip", "ballot.json"):
            target = directory / phase / name
            scores.save(target, (root / phase / name).read_bytes())
            records[phase + "/" + name] = scores.hashfile(target)
        name = phase + "/mapping.json"
        scores.save(directory / name, (root / "keys" / (phase + ".json")).read_bytes())
        records[name] = scores.hashfile(directory / name)
    scores.save(directory / "joined.json", scores.encode(rows))
    records["joined.json"] = scores.hashfile(directory / "joined.json")
    result.update(
        files=records,
        freeze_sha256=freeze_sha,
        score_sha256=scores.hashfile(dest / "score.json"),
    )
    scores.save(directory / "summary.json", scores.encode(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["F", "C", "join"])
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--free-sha256")
    p.add_argument("--candidate-sha256")
    p.add_argument("--release", type=Path, default=scores.GEN)
    p.add_argument("--private", type=Path, default=PRIVATE)
    p.add_argument("--out", type=Path, default=scores.OUT)
    args = p.parse_args()
    if args.phase == "join":
        join(
            args.private,
            args.out,
            args.freeze_sha256,
            args.free_sha256,
            args.candidate_sha256,
        )
    else:
        print(
            prepare(
                args.phase,
                args.release,
                args.private,
                args.freeze_sha256,
                args.free_sha256,
            )
        )
