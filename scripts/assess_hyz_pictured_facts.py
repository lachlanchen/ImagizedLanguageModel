"""Score externally sealed, piece-excluded answers against the Schwartz feature ledger."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from scripts.etym import oracle_account_data as native
from scripts.etym import schwartz_propositions as labels
from scripts.verify_schwartz_propositions import edit_distance

ROOT = native.ROOT
SOURCE = ROOT / "references/evidence/hyz_pictured_facts"
SIGN = ROOT / "references/evidence/oracle_account_reading"
PUBLIC = ROOT / "references/evidence/hyz_pictured_facts_assessment"
FIELDS = tuple(labels.QUESTIONS)
VIEWS = ("rubbing", "facsimile")
ARMS = ("context", "bag", "nearest", "majority")
CONTROLS = ARMS[1:]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(name, obj):
    (PUBLIC / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def authenticate(path, expected):
    require(native.hash_file(path) == expected, str(path))
    receipt = json.loads(path.read_bytes())
    for section, root in (("files", path.parent), ("bindings", ROOT)):
        for name, pin in receipt[section].items():
            require(native.hash_file(root / name) == pin, name)
    return receipt


def numerically(row):
    return int(row["piece"][2:]), int(row["id"].split("/")[1])


def join(pin):
    receipt = authenticate(SOURCE / "freeze.json", pin)
    key = str((SIGN / "freeze.json").relative_to(ROOT))
    authenticate(SIGN / "freeze.json", receipt["bindings"][key])
    roster = {r["id"]: r for r in native.roster("huadong")}
    signs = {r["id"]: r["views"] for r in native.jsonlines(SIGN / "huadong.emissions.jsonl.gz")}
    refs = {f"{a['piece']}/{a['group_index']}": a for a in labels.features()}
    out = list(native.jsonlines(SOURCE / "outputs.jsonl.gz"))
    require(len(out) == len(refs) == len({r["id"] for r in out}) == 95, "Duplicate or absent accounts")
    require(set(refs) == {r["id"] for r in out}, "Account membership")
    require(out == sorted(out, key=numerically), "Source order")
    pixels = {}
    nonempty = {}
    for r in out:
        rid = r["id"]
        a = refs[rid]
        require((r["account"], r["tier"], r["fold"], r["piece"]) ==
                (a["account"], a["tier"], a["piece"], a["piece"]), f"Address {rid}")
        require(set(r["views"]) == set(r["sources"]) == set(VIEWS), "View schema")
        for v in VIEWS:
            content = native.strip(roster[rid], v)
            digest = sha256(content).hexdigest()
            require(digest == r["sources"][v] == signs[rid][v]["source"], f"Native pixels {rid}/{v}")
            pixels[digest] = content
            with Image.open(BytesIO(content)) as im:
                nonempty[digest] = im.getextrema() != (255, 255)
            require(set(r["views"][v]) == set(ARMS), "Arm schema")
            require(all(set(x) == set(FIELDS) for x in r["views"][v].values()), "Question schema")
        r["gold"] = {k: a["features"].get(k) for k in FIELDS}

    pieces = sorted({r["piece"] for r in out}, key=lambda p: int(p[2:]))
    require(len(pieces) == 52 and set(receipt["folds"]) == set(pieces), "Piece folds")
    exclusions = {}
    for piece in pieces:
        held = [r for r in out if r["piece"] == piece]
        blocked = {h for r in held for h in r["sources"].values() if nonempty[h]}
        train = [r for r in out if r["piece"] != piece and blocked.isdisjoint(r["sources"].values())]
        require([r["id"] for r in train] == receipt["folds"][piece], f"Training roster {piece}")
        exclusions[piece] = len(out) - len(held) - len(train)
        for r in held:
            r["seen"] = {}
            r["correct"] = {v: {arm: {} for arm in ARMS} for v in VIEWS}
            distances = {}
            for v in VIEWS:
                query = signs[r["id"]][v]["methods"]["context"]["ids"]
                distances[v] = []
                for t in train:
                    other = signs[t["id"]][v]["methods"]["context"]["ids"]
                    distances[v].append(Fraction(edit_distance(query, other), max(1, len(query), len(other))))
            for field in FIELDS:
                gold = r["gold"][field]
                usable = [i for i, t in enumerate(train) if t["gold"][field] is not None]
                counts = Counter(train[i]["gold"][field] for i in usable)
                majority = min(counts, key=lambda x: (-counts[x], x)) if counts else None
                r["seen"][field] = (gold in counts) if gold is not None else None
                for v in VIEWS:
                    nearest = (train[min(usable, key=lambda i: (distances[v][i], i))]["gold"][field]
                               if usable else None)
                    require(r["views"][v]["nearest"][field] == nearest, f"Nearest {r['id']} {v} {field}")
                    require(r["views"][v]["majority"][field] == majority, f"Majority {r['id']} {field}")
                    for arm in ARMS:
                        value = r["views"][v][arm][field]
                        require(value in counts if counts else value is None, "Nontraining answer")
                        r["correct"][v][arm][field] = (value == gold) if gold is not None else None
    return out, refs, pixels, exclusions


def counts(rows, field):
    observed = [r for r in rows if r["gold"][field] is not None]
    return dict(n=len(observed), pieces=len({r["piece"] for r in observed}),
                seen=sum(r["seen"][field] for r in observed),
                hits={v: {arm: sum(r["correct"][v][arm][field] for r in observed)
                          for arm in ARMS} for v in VIEWS})


def contrast_ledger(rows):
    by_account = {r["account"]: r for r in rows}
    pairs = []
    for c in native.jsonlines(labels.PUBLIC / "contrasts.jsonl.gz"):
        if not c["same_piece"]:
            continue
        a, b = sorted((by_account[c["a"]], by_account[c["b"]]), key=numerically)
        field = c["slot"]
        require(a["gold"][field] != b["gold"][field] and a["piece"] == b["piece"], "Contrast address")
        pairs.append(dict(slot=field, piece=a["piece"], ids=[a["id"], b["id"]],
                          accounts=[a["account"], b["account"]], answers=[a["gold"][field], b["gold"][field]],
                          near=c["source_near"],
                          both={v: {m: a["correct"][v][m][field] and b["correct"][v][m][field]
                                    for m in ARMS} for v in VIEWS}))
    positions = {r["id"]: i for i, r in enumerate(rows)}
    return sorted(pairs, key=lambda p: (POSITIONS[p["slot"]], *(positions[r] for r in p["ids"])))


POSITIONS = {key: i for i, key in enumerate(FIELDS)}


def decision(rows, pairs):
    groups = defaultdict(list)
    for r in rows:
        if r["gold"]["topic"] is not None:
            groups[r["piece"]].append(r)
    draw = np.random.Generator(np.random.PCG64(20261205)).integers(0, len(groups), (10000, len(groups)))
    result = {}
    for v in VIEWS:
        rates = {m: np.array([np.mean([r["correct"][v][m]["topic"] for r in values])
                              for values in groups.values()]) for m in ARMS}
        paired = {}
        for m in CONTROLS:
            difference = rates["context"] - rates[m]
            ci = np.percentile(difference[draw].mean(axis=1), [2.5, 97.5])
            outcomes = Counter((r["correct"][v]["context"]["topic"], r["correct"][v][m]["topic"])
                               for values in groups.values() for r in values)
            paired[m] = dict(delta=float(difference.mean()), ci95=ci.tolist(),
                             gains=outcomes[True, False], losses=outcomes[False, True],
                             both=outcomes[True, True], neither=outcomes[False, False])
        successes = [p for p in pairs if p["slot"] == "topic" and p["both"][v]["context"]]
        result[v] = dict(piece_rates={m: float(x.mean()) for m, x in rates.items()}, paired=paired,
                         both_correct=len(successes), both_pieces=len({p["piece"] for p in successes}),
                         passed=bool(successes) and all(p["ci95"][0] > 0 for p in paired.values()))
    return result


def specimens(rows, pairs, refs, pixels):
    by_id = {r["id"]: r for r in rows}
    addresses = {c["account"]: c["source"] for tier in ("exact", "expanded") for c in labels.cases(tier)}
    index = {}
    archive = {}
    for v in VIEWS:
        scored = [r for r in rows if r["correct"][v]["context"]["topic"] is not None]
        selectors = {}
        for key, flags in (("first_gain_vs_nearest", (True, False)), ("first_loss_vs_nearest", (False, True))):
            selectors[key] = next(([r["id"]] for r in scored if (r["correct"][v]["context"]["topic"],
                                                                r["correct"][v]["nearest"]["topic"]) == flags), [])
        selectors["first_both_topic"] = next((p["ids"] for p in pairs if p["slot"] == "topic"
                                               and p["both"][v]["context"]), [])
        index[v] = {}
        for kind, ids in selectors.items():
            index[v][kind] = []
            for rid in ids:
                r = by_id[rid]
                edition = refs[rid]
                addr = addresses[r["account"]][v]
                member = f"{v}/{kind}/{rid.replace('/', '_')}.png"
                archive[member] = pixels[r["sources"][v]]
                index[v][kind].append(dict(id=rid, account=r["account"], gold=r["gold"]["topic"],
                                            predictions={m: r["views"][v][m]["topic"] for m in ARMS},
                                            source=r["sources"][v], member=member, photo=addr["member"],
                                            photo_sha256=addr["member_sha256"],
                                            sign_boxes_xywh=[c["xywh"] for c in addr["crops"]],
                                            english_addresses=edition["english"]))
    with ZipFile(PUBLIC / "specimens.zip", "w") as z:
        for member, content in archive.items():
            z.writestr(ZipInfo(member), content)
    write_json("specimens.json", index)


def assess(pin):
    rows, refs, pixels, exclusions = join(pin)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    pairs = contrast_ledger(rows)
    native.write_rows(PUBLIC / "scores.jsonl.gz", rows)
    native.write_rows(PUBLIC / "pairs.jsonl.gz", pairs)
    specimens(rows, pairs, refs, pixels)
    fields = {tier: {f: counts([r for r in rows if tier == "combined" or r["tier"] == tier], f)
                     for f in FIELDS} for tier in ("combined", "exact", "expanded")}
    primary = decision(rows, pairs)
    contrasts = {}
    for f in FIELDS:
        ps = [p for p in pairs if p["slot"] == f]
        contrasts[f] = dict(pairs=len(ps), pieces=len({p["piece"] for p in ps}),
                            both={v: {m: sum(p["both"][v][m] for p in ps) for m in ARMS} for v in VIEWS},
                            both_pieces={v: {m: len({p["piece"] for p in ps if p["both"][v][m]})
                                             for m in ARMS} for v in VIEWS})
    write_json("result.json", dict(
        freeze_sha256=pin, accounts=len(rows), folds=len(exclusions),
        other_piece_image_duplicates_excluded=sum(exclusions.values()), fields=fields,
        contrasts=contrasts, topic_decision=primary, passed=all(v["passed"] for v in primary.values()),
        files={f: native.hash_file(PUBLIC / f) for f in ("scores.jsonl.gz", "pairs.jsonl.gz",
                                                           "specimens.json", "specimens.zip")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha", required=True)
    assess(parser.parse_args().freeze_sha)
