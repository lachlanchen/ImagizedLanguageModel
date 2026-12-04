"""Recount the twelve categorical questions from native sign IDs and addressed features."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import gzip
import json

import networkx as nx

from scripts.etym.schwartz_propositions import ABSENT_SIGNS, PUBLIC, ROOT, STRICT_BLOCK

QUESTIONS = (
    "topic", "relation", "divination_day", "event_day", "divination_time",
    "event_time", "polarity", "weather", "actor", "patient", "recipient", "place",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for x in left:
        current = [previous[0] + 1]
        for i, y in enumerate(right):
            current.append(min(current[-1] + 1, previous[i + 1] + 1, previous[i] + (x != y)))
        previous = current
    return previous[-1]


def verify():
    result = json.loads((PUBLIC / "result.json").read_bytes())
    for name, expected in result["files"].items():
        assert digest(PUBLIC / name) == expected, name
    rows = read_jsonl(PUBLIC / "features.jsonl.gz")
    src = ROOT / "artifacts/oracle_semantic_sources/data.json"
    assert digest(src) == result["source_sha256"]
    original = json.loads(src.read_bytes())
    signs = {}
    for row in rows:
        piece = original[row["piece_index"]]
        group = piece["RecordUtilSentenceGroupVoList"][row["group_index"]]
        assert piece["RubbingName"] == row["piece"]
        assert group["GroupCategory"] == "InscriptionSentence" + row["account"].split(".")[1]
        ordered = sorted(group["RecordUtilOracleCharVoList"], key=lambda x: x["OrderNumber"])
        labels = [x.get("Label") for x in ordered]
        raw = json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode()
        assert sha256(raw).hexdigest() == row["source_sign_ids_sha256"]
        signs[row["account"]] = labels
    assert len(signs) == len(rows)

    details = {}
    verified = {}
    for tier, report in result["reports"].items():
        records = [r for r in rows if tier == "combined" or r["tier"] == tier]
        piece_of = {r["account"]: r["piece"] for r in records}
        assert report["accounts"] == len(records) and report["pieces"] == len(set(piece_of.values()))
        pair_info = []
        for a, b in combinations(records, 2):
            x, y = signs[a["account"]], signs[b["account"]]
            near = distance = None
            if min(len(x), len(y)) >= 4 and all(
                isinstance(v, str) and v.strip().casefold() not in ABSENT_SIGNS for v in x + y
            ):
                distance = edit_distance(x, y)
                near = distance <= 2 and 3 * distance <= max(len(x), len(y))
            pair_info.append((a, b, near, distance))

        for field in QUESTIONS:
            expected = report["questions"][field]
            counts = Counter()
            carriers = defaultdict(set)
            for r in records:
                if field in r["features"]:
                    value = r["features"][field]
                    counts[value] += 1
                    carriers[value].add(r["piece"])
            assert counts == expected["value_counts"]
            assert sum(counts.values()) == expected["answered"]
            assert {k: len(v) for k, v in carriers.items()} == expected["pieces_by_value"]
            graph = defaultdict(nx.Graph)
            indeterminate = 0
            for a, b, near, distance in pair_info:
                x, y = a["features"], b["features"]
                if field not in x or field not in y or x[field] == y[field]:
                    continue
                if field not in {"topic", "relation", "weather"} and (
                    "relation" not in x or x["relation"] != y.get("relation")
                ):
                    continue
                pair = (a["account"], b["account"])
                same = a["piece"] == b["piece"]
                other = {k for k in x.keys() | y.keys() if k != field and x.get(k) != y.get(k)}
                isolated = (not other and not a["tentative"] and not b["tentative"]
                            and set(a["flags"]) == set(b["flags"])
                            and not STRICT_BLOCK.intersection(a["flags"]))
                graph["all"].add_edge(*pair)
                graph["same_piece" if same else "different_piece"].add_edge(*pair)
                if near is None:
                    indeterminate += 1
                for label, present in (("isolated", isolated), ("near", near),
                                       ("same_piece_near", same and near),
                                       ("same_piece_isolated", same and isolated)):
                    if present:
                        graph[label].add_edge(*pair)
                if tier == "combined" and (same or isolated or near):
                    details[(field, *pair)] = (same, near, distance, sorted(other), isolated)
            assert expected["near_indeterminate_or_short"] == indeterminate
            for k in ("all", "same_piece", "different_piece", "near", "same_piece_near",
                      "isolated", "same_piece_isolated"):
                g = graph[k]
                assert expected[k] == dict(
                    pairs=g.number_of_edges(), accounts=len(g),
                    pieces=len({piece_of[i] for i in g}),
                    max_account_disjoint_pairs=len(nx.max_weight_matching(g, maxcardinality=True)),
                ), (tier, field, k)
            qualifies = (sum(len(v) >= 8 for v in carriers.values()) >= 2
                         and len({piece_of[i] for i in graph["same_piece"]}) >= 8)
            assert expected["qualifies"] == qualifies
        verified[tier] = dict(accounts=len(records), pieces=len(set(piece_of.values())),
                              strict_questions=sum(s["answered"] for s in report["questions"].values()))
    ledger = read_jsonl(PUBLIC / "contrasts.jsonl.gz")
    assert len(details) == len(ledger)
    for r in ledger:
        assert details.pop((r["slot"], r["a"], r["b"])) == (
            r["same_piece"], r["source_near"], r["sign_distance"],
            sorted(r["other_differing_slots"]), r["isolated"],
        )
    assert not details
    roster = json.loads((PUBLIC / "topic.sources.json").read_bytes())
    bridge = {r["account"]: r for r in read_jsonl(ROOT / "references/evidence/hyz_accounts/reader.inputs.jsonl.gz")}
    selected = sorted((r for r in rows if "topic" in r["features"]),
                      key=lambda r: (r["piece_index"], r["group_index"]))
    assert len(roster) == len(selected)
    for r, source in zip(selected, roster):
        assert source["id"] == "HYZ/" + r["account"] and source["tier"] == r["tier"]
        assert source["piece"] == r["piece"] and source["account"] == r["account"]
        assert source["reader_id"] == bridge[r["account"]]["reader_id"]
        assert source["reader_64_rubbing_sha256"] == bridge[r["account"]]["reader_png_sha256"]["rubbing"]
    receipt = dict(verified=verified, fields=list(QUESTIONS), contrast_rows=len(ledger),
                   eligible_topic_sources=len(roster), eligible_topic_pieces=len({r["piece"] for r in roster}),
                   result_sha256=digest(PUBLIC / "result.json"), roster_sha256=digest(PUBLIC / "topic.sources.json"),
                   verifier_sha256=digest(Path(__file__)),
                   annotation_review="One interpretation of each printed account. Recount verifies arithmetic and joins.")
    (PUBLIC / "recount.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    verify()
