"""Authenticate and mask the original 48 seal-gloss cases, then restore two sealed ballots."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import secrets
from zipfile import ZipFile

import numpy as np

from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_codh_source as codh
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows, sha
from scripts.review_tla_translation import zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_derivative_heads import verified
from scripts.score_seal_gloss_cost import literal
from scripts.score_visual_derivative import zipped_rows
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss

BASE = Path("references/evidence")
OUT = BASE / "seal_gloss_meaning_assessment"
PRIVATE = Path("artifacts/seal_gloss_meaning_readings")
NATIVE = BASE / "shuowen_seal_gloss"
QWEN = BASE / "seal_gloss_qwen"
COST = BASE / "seal_gloss_cost"
GOLD = BASE / "shuowen_seal_gloss_assessment"
PROTOCOL = Path("references/seal_gloss_meaning_assessment_protocol.md")
ARMS = ("open_learned", "open_optical", "closed_learned", "qwen")
ROLES = ("primary", "secondary")
SPLITS = ("dev", "test")
PINS = {
    PROTOCOL: "59ac36ef1e210a28b1e0a56a3727c086f8273e854ac70be93d73e9a2ab2ae137",
    COST
    / "result.json": "d17e1530123a01ac671f72db107b3a78e7b290da228e8765058fcbd8f66119e2",
    COST
    / "pairs.jsonl.gz": "6bff51116d432b061b6b7ca4b56bb46169d681a7341aadbabf2c3398b731b611",
    QWEN
    / "reservation.json": "a452c33368392d8b4a04c3666acec38e975696642b12d064642e1b113ab81a0e",
    NATIVE
    / "freeze.json": "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d",
    QWEN
    / "freeze.json": "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f",
    GOLD
    / "result.json": "146c1c54608b3033a44b77a053c7a886bfbd19c32030316958eb16b706c27f13",
}
RUBRIC = """Judge the candidate's meaning against the recorded opening for the identified head.
Read the full Xu entry for context and consult the original JPEG in crops.zip under the source hash.
Whole means the opening sense is fully expressed, including essential restrictions. A defensible
paraphrase can earn whole. Ignore punctuation, a correct prefixed headword and the presence or absence
of final 也. Merely naming the character cannot earn whole. A different sense, material contradiction
or unsupported addition precludes whole. Partial requires substantive supported content; none includes
irrelevance, contradiction without supported meaning, topical resemblance alone, and empty answers.
Explain the correspondence or error for each card, and mark uncertainty separately."""


def audit_sources():
    for path, pin in PINS.items():
        require(file_sha(path) == pin, "Changed input: " + str(path))
    for root in (NATIVE, QWEN):
        verified(root / "freeze.json", PINS[root / "freeze.json"])
    cost = read(COST / "result.json")
    ledger = GOLD / "scores.jsonl.gz"
    require(
        cost["bindings"]
        == {
            "native": PINS[NATIVE / "freeze.json"],
            "qwen": PINS[QWEN / "freeze.json"],
            "scores": file_sha(ledger),
        }
        and cost["pairs_sha256"] == PINS[COST / "pairs.jsonl.gz"]
        and read(GOLD / "result.json")["ledgers_sha256"] == file_sha(ledger),
        "Original grades differ",
    )
    gold = {r["id"]: r for r in read_rows(ledger)}
    xu = {r["id"]: r for r in codh.xu_entries()}
    pairs = read_rows(COST / "pairs.jsonl.gz")
    reserved = read(QWEN / "reservation.json")["cases"]
    qrows = read(QWEN / "responses.json")["cases"]
    require(
        len(pairs)
        == len({r["id"] for r in pairs})
        == len({r["group"] for r in pairs})
        == 48
        and [r["split"] for r in pairs] == ["dev"] * 24 + ["test"] * 24,
        "Wrong panel",
    )
    emissions = {
        s: {r["id"]: r for r in read_rows(NATIVE / (s + ".emissions.jsonl.gz"))}
        for s in SPLITS
    }
    originals, cases = {}, []
    with codh.crop_archive() as jpeg, ZipFile(QWEN / "raw.zip") as raw:
        for s in SPLITS:
            population = list(emissions[s].values())
            population.sort(
                key=lambda v: (
                    sha(("seal-gloss-qwen-v1|" + s + "|" + v["id"]).encode()),
                    v["id"],
                )
            )
            first_by_group = {}
            for v in population:
                first_by_group.setdefault(v["group"], v["id"])
            require(
                list(first_by_group.values())[:24]
                == [r["id"] for r in pairs if r["split"] == s],
                "Original family ranks differ",
            )
        for p, rq, q in zip(pairs, reserved, qrows, strict=True):
            rid, s = p["id"], p["split"]
            n, g = emissions[s][rid], gold[rid]
            require(
                all(
                    p[k] == rq[k] == q[k] == n[k] == g[k]
                    for k in ("source", "id", "group")
                )
                and s == rq["split"] == q["split"] == g["split"],
                "Source address differs",
            )
            blob = jpeg(rid)
            with ZipFile(NATIVE / (s + ".pixels.zip")) as bank:
                require(
                    blob == bank.read(p["source"] + ".jpg")
                    and sha(blob) == p["source"],
                    "Wrong crop",
                )
            originals[p["source"] + ".jpg"] = blob
            entry = xu[g["xu_id"]]
            require(
                entry["char"] == g["head"]
                and compact_gloss(entry["text"]) == g["gloss"] == p["target"],
                "Wrong Xu opening",
            )
            qtext = raw.read(q["utf8_member"])
            require(
                qtext.decode() == q["text"] == p["text"]
                and sha(qtext) == q["utf8_sha256"]
                and p["stop"] == q["stop"]
                and n["status"] == "read",
                "Wrong reply/status",
            )
            arms = {}
            for arm in ARMS:
                if arm == "qwen":
                    answer, stop = qtext.decode(), q["stop"]
                else:
                    answer, stop = n["arms"][arm]["gloss"], "retrieved"
                exact = (literal(answer) if arm == "qwen" else answer) == g[
                    "gloss"
                ] and stop in ("retrieved", "eos")
                require(exact == p[arm], "Original literal grade differs")
                arms[arm] = dict(answer=answer, stop=stop, literal=exact)
            cases.append(
                dict(
                    id=rid,
                    group=p["group"],
                    split=s,
                    source=p["source"],
                    head=entry["char"],
                    xu_id=entry["id"],
                    opening=g["gloss"],
                    xu_text=entry["text"],
                    variants=entry.get("variants", []),
                    fanqie=entry.get("fanqie"),
                    arms=arms,
                )
            )
    return cases, originals


def prepare():
    rows, images = audit_sources()
    save(PRIVATE / "keys/rows.jsonl.gz", zipped_rows(rows))
    receipts = {}
    for role in ROLES:
        seed_path = PRIVATE / "keys" / (role + ".seed")
        if not seed_path.exists():
            save(seed_path, secrets.token_bytes(32))
            seed_path.chmod(0o600)
        cards, lookup = [], {}
        seed = seed_path.read_bytes()
        for row in rows:
            distinct = defaultdict(list)
            for method, reply in row["arms"].items():
                distinct[reply["answer"]].append(method)
            for answer, methods in distinct.items():
                cid = h(seed, row["id"], answer)
                require(cid not in lookup, "Card key collision")
                cards.append(
                    dict(
                        id=cid,
                        answer=answer,
                        **{
                            k: row[k]
                            for k in (
                                "source",
                                "head",
                                "opening",
                                "xu_text",
                                "variants",
                                "fanqie",
                            )
                        },
                    )
                )
                lookup[cid] = dict(id=row["id"], methods=methods)
        folder = PRIVATE / role
        save(folder / "crops.zip", zip_bytes(images))
        zpin = file_sha(folder / "crops.zip")
        save(
            folder / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda v: v["id"]),
                    crops_sha256=zpin,
                    rubric=RUBRIC,
                    credit="Seal Character Dataset TE00039, NIJL, CODH/DHII and Kyoto University (CC BY-SA 4.0). Xu Shen, Shuowen jiezi, revised by Xu Xuan and colleagues; digital transcription from Shuowen.org (Apache-2.0).",
                )
            ),
        )
        mapping = PRIVATE / "keys" / (role + ".json")
        save(mapping, encode(lookup))
        receipts[role] = dict(
            cards=len(cards),
            packet=file_sha(folder / "packet.json"),
            crops=zpin,
            mapping=file_sha(mapping),
        )
    save(
        OUT / "packet_seal.json",
        encode(
            dict(
                inputs={str(p): v for p, v in PINS.items()},
                rows=file_sha(PRIVATE / "keys/rows.jsonl.gz"),
                reviewers=receipts,
            )
        ),
    )
    print(receipts)


def summarize(votes):
    by_arm = {}
    for arm in ARMS:
        subset = [v for v in votes if v["arm"] == arm]
        require(len(subset) == 24, "Incomplete split")
        changes = {}
        for key, before, after in (
            ("upgrade", False, True),
            ("downgrade", True, False),
        ):
            changed = [
                v
                for v in subset
                if v["literal"] == before and v["stopped_whole"] == after
            ]
            changes[key] = [v["id"] for v in changed]
        by_arm[arm] = dict(
            n=len(subset),
            visible=Counter(v["fidelity"] for v in subset),
            stopped_whole=sum(v["stopped_whole"] for v in subset),
            literal=sum(v["literal"] for v in subset),
            uncertain=sum(v["uncertain"] for v in subset),
            upgrades=len(changes["upgrade"]),
            downgrades=len(changes["downgrade"]),
            changed_ids=changes,
        )
    measures = {(v["group"], v["arm"]): v["stopped_whole"] for v in votes}
    groups = sorted({v["group"] for v in votes}, key=str.encode)
    require(len(measures) == 96 and len(groups) == 24, "Bad family pairing")
    paired = {}
    for a, b in combinations(ARMS, 2):
        outcomes = [(measures[g, a], measures[g, b]) for g in groups]
        diffs = np.asarray([int(x) - int(y) for x, y in outcomes])
        draws = np.random.Generator(np.random.PCG64(20261218)).choice(
            diffs, (10000, 24), replace=True
        )
        paired[a + "__" + b] = dict(
            first=a,
            second=b,
            both=outcomes.count((True, True)),
            first_only=outcomes.count((True, False)),
            second_only=outcomes.count((False, True)),
            neither=outcomes.count((False, False)),
            difference=float(diffs.mean()),
            interval=np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist(),
        )
    return dict(arms=by_arm, paired=paired)


def join(seal_pin, primary, secondary):
    require(
        file_sha(OUT / "packet_seal.json") == seal_pin and primary != secondary,
        "Wrong packet seal or repeated ballot",
    )
    pins = dict(zip(ROLES, (primary, secondary), strict=True))
    for role, pin in pins.items():
        require(file_sha(PRIVATE / role / "ballot.json") == pin, "Unsealed ballot")
    seal = read(OUT / "packet_seal.json")
    rows, crops = audit_sources()
    require(sha(zipped_rows(rows)) == seal["rows"], "Changed historical rows")
    lookup = {r["id"]: r for r in rows}
    votes, by_card, counts = [], {}, {}
    for role, pin in pins.items():
        where = PRIVATE / role
        material = seal["reviewers"][role]
        packet = read(where / "packet.json")
        key = PRIVATE / "keys" / (role + ".json")
        ballot = read(where / "ballot.json")
        require(
            file_sha(where / "packet.json")
            == material["packet"]
            == ballot["packet_sha256"]
            and file_sha(where / "crops.zip")
            == material["crops"]
            == sha(zip_bytes(crops))
            and file_sha(key) == material["mapping"]
            and ballot["reviewer"]
            and ballot["familiarity"],
            "Changed packet",
        )
        mapping = read(key)
        labels = {}
        all_votes = []
        for c, v in zip(packet["cards"], ballot["votes"], strict=True):
            require(
                c["id"] == v["id"]
                and v["fidelity"] in ("whole", "partial", "none")
                and isinstance(v["uncertain"], bool)
                and v["reason"].strip(),
                "Invalid vote",
            )
            m = mapping.pop(c["id"])
            r = lookup[m["id"]]
            require(
                all(
                    r[k] == c[k]
                    for k in (
                        "source",
                        "head",
                        "opening",
                        "xu_text",
                        "variants",
                        "fanqie",
                    )
                )
                and (r["id"], c["answer"]) not in labels,
                "Wrong displayed context",
            )
            arms = {a for a, rep in r["arms"].items() if rep["answer"] == c["answer"]}
            require(arms == set(m["methods"]), "Bad restored arm mapping")
            labels[r["id"], c["answer"]] = v["fidelity"]
            for a in sorted(arms):
                reply = r["arms"][a]
                whole = (
                    v["fidelity"] == "whole"
                    and bool(reply["answer"].strip())
                    and reply["stop"] in ("eos", "retrieved")
                )
                all_votes.append(
                    dict(
                        id=r["id"],
                        split=r["split"],
                        group=r["group"],
                        source=r["source"],
                        head=r["head"],
                        xu_id=r["xu_id"],
                        opening=r["opening"],
                        arm=a,
                        reviewer=role,
                        card=c["id"],
                        **reply,
                        fidelity=v["fidelity"],
                        uncertain=v["uncertain"],
                        reason=v["reason"],
                        stopped_whole=whole,
                    )
                )
        require(
            not mapping and len(labels) == material["cards"] and len(all_votes) == 192,
            "Incomplete join",
        )
        rank = {r["id"]: i for i, r in enumerate(rows)}
        all_votes.sort(key=lambda v: (rank[v["id"]], ARMS.index(v["arm"])))
        counts[role] = dict(
            ballot=pin,
            familiarity=ballot["familiarity"],
            splits={
                s: summarize([v for v in all_votes if v["split"] == s]) for s in SPLITS
            },
        )
        save(OUT / (role + ".ballot.json"), (where / "ballot.json").read_bytes())
        by_card[role] = labels
        votes.extend(all_votes)
    require(
        by_card["primary"].keys() == by_card["secondary"].keys(),
        "Reader populations differ",
    )
    concordance = {}
    for s in (*SPLITS, "all"):
        agreed = [
            (v, by_card["secondary"][key])
            for key, v in by_card["primary"].items()
            if s == "all" or lookup[key[0]]["split"] == s
        ]
        concordance[s] = agreement(agreed)
        concordance[s]["whole_equal"] = sum(
            (a == "whole") == (b == "whole") for a, b in agreed
        )
    save(OUT / "judgments.jsonl.gz", zipped_rows(votes))
    files = [
        "packet_seal.json",
        "judgments.jsonl.gz",
        *(role + ".ballot.json" for role in ROLES),
    ]
    result = dict(
        inputs=seal["inputs"],
        cohort=48,
        judgments=len(votes),
        reviewers=counts,
        agreement=concordance,
        files={f: file_sha(OUT / f) for f in files},
        scope="Retrospective reference-assisted semantic grading on the original 24 + 24 cost-panel families.",
    )
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("prepare")
    j = sub.add_parser("join")
    for arg in ("seal", "primary", "secondary"):
        j.add_argument(arg)
    args = p.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        join(args.seal, args.primary, args.secondary)
