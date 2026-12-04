"""Join model-blind factual annotations to independently authenticated HYZ account spans."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import argparse
import gzip
import json

import networkx as nx
from rapidfuzz.distance import Levenshtein

from scripts.etym import qualify_oracle_meanings as original

ROOT = original.ROOT
PRIVATE = ROOT / "artifacts/schwartz_proposition"
PUBLIC = ROOT / "references/evidence/schwartz_proposition"
PROTOCOL = ROOT / "references/schwartz_proposition_protocol.md"
FIELDS = (
    "topic",
    "relation",
    "frame",
    "divination_day",
    "event_day",
    "divination_time",
    "event_time",
    "polarity",
    "weather",
    "actor",
    "patient",
    "recipient",
    "place",
)
ABSENT_SIGNS = {
    "",
    "?",
    "？",
    "□",
    "〓",
    "�",
    "未識",
    "未知",
    "unknown",
    "null",
    "n/a",
    "none",
    "unidentified",
    "-1",
    "0",
    "other",
    "others",
    "其它",
    "其他",
}
SLOTS = tuple(f for f in FIELDS if f != "frame")
MATCH_RELATION = set(SLOTS) - {"topic", "relation", "weather"}
STRICT_BLOCK = {
    "multiple_independent_predicates",
    "damaged_principal_event",
    "ambiguous_principal_event",
    "partial_qualification",
    "subordinate_preparation_clause",
    "alternative_reading",
}


def sha(raw):
    return sha256(raw).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def order(case):
    return sha(("schwartz-proposition-v1|" + case["account"]).encode()), case["account"]


def cases(tier):
    if tier == "exact":
        ledger = original.PUBLIC / "strict_lines.jsonl.gz"
        need(
            sha(ledger.read_bytes())
            == "168e62e85b076bef2816acf0ad0778089a6ffe30d75765238a68a525378be7aa",
            "Changed exact tier",
        )
        with gzip.open(ledger, "rb") as f:
            items = [
                dict(
                    account=r["account"],
                    piece=r["id"],
                    piece_index=r["piece_index"],
                    group_index=r["group_index"],
                    english=[r["english_first_line"]],
                    source=r["source_images"],
                    original=r,
                )
                for r in map(json.loads, f)
            ]
    else:
        from scripts.etym import hyz_accounts as new

        items = list(new.cases())
    return sorted(items, key=order)


def text(tier, r):
    if tier == "exact":
        return original.read_answer(r["original"])
    from scripts.etym import hyz_accounts as new

    return new.read_answer(r)


def packet(tier):
    """Write renderings locally, withholding all piece and transcription variables."""
    out = PRIVATE / (tier + ".packet.json")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    rows = cases(tier)
    raw = json.dumps(
        [dict(ordinal=i, rendering=text(tier, r)) for i, r in enumerate(rows, 1)],
        ensure_ascii=False,
    ).encode()
    if out.exists():
        need(out.read_bytes() == raw, "Existing private packet differs")
    else:
        out.write_bytes(raw)


def assemble(tier, pieces):
    rows = cases(tier)
    ballot = load(PUBLIC / (tier + ".first.json"))
    need(len(rows) == len(ballot), "Incomplete blind ballot")
    changes = {c["ordinal"]: c for c in load(PUBLIC / (tier + ".corrections.json"))}
    records = []
    signs = {}
    for i, (r, v) in enumerate(zip(rows, ballot), 1):
        need(i == v["ordinal"], "Ballot sequence changed")
        values = {**v, **changes.get(i, {}).get("set", {})}
        piece = pieces[r["piece_index"]]
        need(piece["RubbingName"] == r["piece"], r["piece"])
        group = piece["RecordUtilSentenceGroupVoList"][r["group_index"]]
        need(
            group["GroupCategory"]
            == "InscriptionSentence" + r["account"].split(".")[1],
            r["account"],
        )
        xs = sorted(group["RecordUtilOracleCharVoList"], key=lambda a: a["OrderNumber"])
        labels = [x.get("Label") for x in xs]
        signs[r["account"]] = labels
        need(
            set(values) <= set(FIELDS) | {"ordinal", "flags", "tentative", "note"},
            "Unknown feature field",
        )
        need(
            not set(values.get("tentative", {})).intersection(
                k for k in FIELDS if values.get(k)
            ),
            "Tentative slot also counted as strict",
        )
        rendering = text(tier, r)
        image = r.get("source", {})
        records.append(
            dict(
                tier=tier,
                account=r["account"],
                piece=r["piece"],
                piece_index=r["piece_index"],
                group_index=r["group_index"],
                ordinal=i,
                english=r["english"],
                rendering_sha256=sha(rendering.encode()),
                pictured_sign_count=len(labels),
                source_sign_ids_sha256=sha(
                    json.dumps(
                        labels, separators=(",", ":"), ensure_ascii=False
                    ).encode()
                ),
                facsimile_member_sha256=image.get("facsimile", {}).get("member_sha256"),
                rubbing_member_sha256=image.get("rubbing", {}).get("member_sha256"),
                features={k: values[k] for k in FIELDS if values.get(k) is not None},
                flags=values.get("flags", []),
                tentative=values.get("tentative", {}),
                note=values.get("note"),
                page_checked=True,
            )
        )
    return records, signs


def disjoint(pairs):
    graph = nx.Graph()
    graph.add_edges_from((p["a"], p["b"]) for p in pairs)
    return len(nx.max_weight_matching(graph, maxcardinality=True))


def census(rows, signs):
    idx = {r["account"]: r for r in rows}
    need(len(idx) == len(rows), "Account duplicated across tiers")
    qs = {f: [] for f in SLOTS}
    for a, b in combinations(rows, 2):
        aa, bb = a["features"], b["features"]
        u, v = signs[a["account"]], signs[b["account"]]
        # OBIMD's absent labels and catch-all labels are not sign identities.
        near = None
        dist = None
        if min(len(u), len(v)) >= 4 and all(
            isinstance(x, str) and x.strip().casefold() not in ABSENT_SIGNS
            for x in u + v
        ):
            dist = Levenshtein.distance(u, v)
            near = dist <= 2 and 3 * dist <= max(len(u), len(v))
        for slot in SLOTS:
            if not aa.get(slot) or not bb.get(slot) or aa[slot] == bb[slot]:
                continue
            if slot in MATCH_RELATION and (
                not aa.get("relation") or aa["relation"] != bb.get("relation")
            ):
                continue
            other = [f for f in FIELDS if f != slot and aa.get(f) != bb.get(f)]
            isolated = (
                not other
                and not (a["tentative"] or b["tentative"])
                and set(a["flags"]) == set(b["flags"])
                and not STRICT_BLOCK.intersection(a["flags"] + b["flags"])
            )
            qs[slot].append(
                dict(
                    slot=slot,
                    a=a["account"],
                    b=b["account"],
                    same_piece=a["piece"] == b["piece"],
                    source_near=near,
                    sign_distance=dist,
                    other_differing_slots=other,
                    isolated=isolated,
                )
            )
    summary = {}
    details = []
    for slot, ps in qs.items():
        by = defaultdict(set)
        vc = Counter()
        for r in rows:
            w = r["features"].get(slot)
            if w:
                by[w].add(r["piece"])
                vc[w] += 1
        within = [p for p in ps if p["same_piece"]]
        near = [p for p in ps if p["source_near"]]
        iso = [p for p in ps if p["isolated"]]
        shared = sorted({idx[p["a"]]["piece"] for p in within})

        def stats(pairs):
            return {
                "pairs": len(pairs),
                "accounts": len({v for p in pairs for v in (p["a"], p["b"])}),
                "pieces": len(
                    {idx[v]["piece"] for p in pairs for v in (p["a"], p["b"])}
                ),
                "max_account_disjoint_pairs": disjoint(pairs),
            }

        summary[slot] = {
            "answered": sum(vc.values()),
            "value_counts": dict(vc),
            "pieces_by_value": {k: len(v) for k, v in by.items()},
            "all": stats(ps),
            "same_piece": stats(within),
            "different_piece": stats([p for p in ps if not p["same_piece"]]),
            "near": stats(near),
            "same_piece_near": stats([p for p in within if p["source_near"]]),
            "near_indeterminate_or_short": sum(p["source_near"] is None for p in ps),
            "isolated": stats(iso),
            "same_piece_isolated": stats([p for p in within if p["isolated"]]),
            "qualifies": sum(len(v) >= 8 for v in by.values()) >= 2
            and len(shared) >= 8,
        }
        details.extend(
            p for p in ps if p["same_piece"] or p["source_near"] or p["isolated"]
        )
    return {
        "accounts": len(rows),
        "pieces": len({r["piece"] for r in rows}),
        "questions": summary,
    }, details


def dump_lines(path, records):
    content = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for r in records
    )
    with path.open("wb") as f, gzip.GzipFile(
        filename="", fileobj=f, mode="wb", mtime=0
    ) as z:
        z.write(content)


def measure(tiers):
    source = original.PRIVATE / "data.json"
    b = source.read_bytes()
    need(sha(b) == original.FILES["data.json"][1], "Changed OBIMD source")
    pieces = json.loads(b)
    all_rows = []
    all_signs = {}
    reports = {}
    details = []
    for tier in tiers:
        r, s = assemble(tier, pieces)
        reports[tier], _ = census(r, s)
        all_rows.extend(r)
        all_signs.update(s)
    reports["combined"], details = census(all_rows, all_signs)
    dump_lines(PUBLIC / "features.jsonl.gz", all_rows)
    dump_lines(PUBLIC / "contrasts.jsonl.gz", details)
    names = [f"{t}.{name}.json" for t in tiers for name in ("first", "corrections")] + [
        "features.jsonl.gz",
        "contrasts.jsonl.gz",
    ]
    result = dict(
        protocol_sha256=sha(PROTOCOL.read_bytes()),
        book_sha256=original.FILES["hyz.full.pdf"][1],
        source_sha256=original.FILES["data.json"][1],
        files={n: sha((PUBLIC / n).read_bytes()) for n in names},
        reports=reports,
    )
    if "expanded" in tiers:
        result["expanded_preparation_sha256"] = sha(
            (ROOT / "references/evidence/hyz_accounts/preparation.json").read_bytes()
        )
    (PUBLIC / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["packet", "measure"])
    ap.add_argument("tiers", nargs="+", choices=["exact", "expanded"])
    args = ap.parse_args()
    if args.action == "packet":
        for tier in args.tiers:
            packet(tier)
    else:
        measure(args.tiers)
