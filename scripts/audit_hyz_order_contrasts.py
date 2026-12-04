"""Count natural order contrasts in 95 frozen, aligned Huayuanzhuang accounts."""
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import hashlib
import json
from pathlib import Path

EVIDENCE = Path("references/evidence")
FEATURES = EVIDENCE/"schwartz_proposition/features.jsonl.gz"
RAW = Path("artifacts/oracle_semantic_sources/data.json")
CORPUS = Path("datasets/ilm_etym/zh/oracle_corpus.jsonl.gz")
FOLD = EVIDENCE/"hyz_pictured_facts/freeze.json"
FIT = Path("models/hyz_factual_reader/fit.json")
DEST = EVIDENCE/"hyz_order_contrasts/result.json"
FIELDS = ("topic", "polarity", "actor", "patient", "recipient", "place")
MISSING = {"", "?", "？", "□", "〓", "�", "未識", "未知", "unknown", "null",
           "n/a", "none", "unidentified", "-1", "0", "other", "others", "其它", "其他"}
CATEGORIES = ("unavailable", "identical_sequence", "reordered_same_multiset", "different_multiset")


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    with gzip.open(path, "rt") as fp:
        return list(map(json.loads, fp))


def known(label):
    return isinstance(label, str) and label.strip().casefold() not in MISSING


def private_use(ch):
    return any(0xE000 <= ord(x) <= 0xF8FF or 0xF0000 <= ord(x) <= 0xFFFFD or
               0x100000 <= ord(x) <= 0x10FFFD for x in ch or "")


def counter_table():
    return {"same_piece": 0, "different_piece": 0}


def contrast(a, b, field):
    x, y = a["features"], b["features"]
    if not x.get(field) or not y.get(field) or x[field] == y[field]:
        return False
    return field == "topic" or bool(x.get("relation") and x["relation"] == y.get("relation"))


def audit():
    frozen = json.loads(FOLD.read_bytes())
    assert pin(FOLD) == json.loads(FIT.read_bytes())["fold_freeze_sha256"]
    assert frozen["bindings"][str(FEATURES)] == pin(FEATURES)
    edition = json.loads(RAW.read_bytes())
    corpus = {r["piece"]:r["groups"] for r in lines(CORPUS)}
    codes = lines(FEATURES)
    cases = {}
    unidentified = []
    pu = Counter()
    for r in codes:
        piece, g = r["piece"], r["group_index"]
        assert r["page_checked"] and edition[r["piece_index"]]["RubbingName"] == piece
        raw = edition[r["piece_index"]]["RecordUtilSentenceGroupVoList"][g]
        assert raw["GroupCategory"] == "InscriptionSentence"+r["account"].split(".")[1]
        children = sorted(raw["RecordUtilOracleCharVoList"], key=lambda c:c["OrderNumber"])
        seq = tuple(c.get("Label") for c in children)
        addr = piece+"/"+str(g)
        assert addr not in cases
        assert len(seq) == r["pictured_sign_count"]
        packed = json.dumps(seq,ensure_ascii=False,separators=(",",":")).encode()
        assert hashlib.sha256(packed).hexdigest() == r["source_sign_ids_sha256"]
        signs = corpus[piece][g]["signs"]
        assert tuple(c["label"] for c in signs) == seq
        pua_count = sum(private_use(s["char"]) for s in signs)
        pu.update(sites=pua_count, accounts=int(bool(pua_count)))
        for i,l in enumerate(seq):
            if not known(l):
                unidentified.append(dict(account=r["account"],id=addr,position=i,
                                         publisher_order=children[i]["OrderNumber"],label=l))
        cases[addr] = dict(r,seq=seq,full=all(map(known,seq)),public_reading=not pua_count)
    assert len(cases) == 95 and len(set(r["account"] for r in codes)) == len(cases)
    cats = {k:counter_table() for k in CATEGORIES}
    strata = ("all", "fully_identified", "identical_sequence", "reordered_same_multiset")
    differences = {tag:{s:counter_table() for s in FIELDS} for tag in strata}
    only_sets = counter_table()
    grouped = defaultdict(list)
    for r in cases.values():
        if r["full"]:
            grouped[tuple(sorted(r["seq"]))].append(r)
    ordered_pairs = []
    for a,b in combinations(cases.values(),2):
        piece_key = "same_piece" if a["piece"] == b["piece"] else "different_piece"
        if not (a["full"] and b["full"]):
            cat = "unavailable"
        elif a["seq"] == b["seq"]:
            cat = "identical_sequence"
        elif Counter(a["seq"]) == Counter(b["seq"]):
            cat = "reordered_same_multiset"
            ordered_pairs.append((a,b))
        else:
            cat = "different_multiset"
            if set(a["seq"]) == set(b["seq"]):
                only_sets[piece_key] += 1
        cats[cat][piece_key] += 1
        for field in FIELDS:
            if contrast(a,b,field):
                differences["all"][field][piece_key] += 1
                if cat != "unavailable":
                    differences["fully_identified"][field][piece_key] += 1
                if cat in differences:
                    differences[cat][field][piece_key] += 1
    buckets = [(a,b) for group in grouped.values() for a,b in combinations(group,2)]
    assert sum(sum(cats[k].values()) for k in ("identical_sequence","reordered_same_multiset")) == len(buckets)
    assert {tuple(sorted((a["account"],b["account"]))) for a,b in ordered_pairs} == {
        tuple(sorted((a["account"],b["account"]))) for a,b in buckets if a["seq"] != b["seq"]}
    overlap = Counter()
    for r in cases.values():
        if not r["full"]:
            continue
        fold = frozen["folds"][r["piece"]]
        assert not any(cases[k]["piece"]==r["piece"] for k in fold)
        same = [cases[k] for k in fold if cases[k]["full"] and cases[k]["seq"]==r["seq"]]
        overlap.update(complete_queries=1,matching_training_transcript=int(bool(same)))
        if r["features"].get("topic"):
            overlap.update(complete_strict_topic_queries=1,
                matching_strict_topic_training_transcript=int(any(c["features"].get("topic") for c in same)))
    topic_pairs = [(a,b) for a,b in ordered_pairs if contrast(a,b,"topic")]
    descriptive_hits = None
    if topic_pairs:
        fn = FOLD.parent/"outputs.jsonl.gz"
        assert frozen["files"][fn.name] == pin(fn)
        outs = {p["account"]:p for p in lines(fn)}
        descriptive_hits = {}
        for view in ("facsimile","rubbing"):
            descriptive_hits[view] = {m:sum(all(outs[r["account"]]["views"][view][m]["topic"]==
                r["features"]["topic"] for r in (a,b)) for a,b in topic_pairs)
                for m in outs[topic_pairs[0][0]["account"]]["views"][view]}
    result = dict(scope="Postfreeze count using nonempty, non-placeholder publisher Label; multiplicity retained.",
        inputs={str(p):pin(p) for p in (RAW,CORPUS,FEATURES,FOLD,FIT)},
        script_sha256=pin(Path(__file__)),
        accounts=len(cases),tiers=dict(Counter(r["tier"] for r in codes)),
        pieces=len(set(r["piece"] for r in codes)), positions=sum(len(r["seq"]) for r in cases.values()),
        full_ids=sum(r["full"] for r in cases.values()), unavailable_positions=unidentified,
        private_use_reading=pu, full_without_private_use=sum(r["full"] and r["public_reading"] for r in cases.values()),
        pairs=cats, same_set_with_different_multiplicity=only_sets, strict_different_answers=differences,
        exact_multiset_buckets=len(grouped),largest_bucket=max(map(len,grouped.values())),
        factual_outer_fold_transcript_overlap=overlap,
        reordered_topic_pairs=len(topic_pairs), paired_topic_both_correct=descriptive_hits)
    DEST.parent.mkdir(exist_ok=True,parents=True)
    DEST.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    audit()
