"""Training-only census of attested two-sentence alternatives in English Wiktionary."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import os
import re
import resource
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "datasets/ilm_etym"
SHARD = CORPUS / "en/etymology_text_00.jsonl.gz"
SOURCE_SHA = "86aa4cfe5b478a2025b958a9c8b7de19dacf43da32ac25e5e716e11349dbbb9e"
OUT = ROOT / "references/evidence/dictionary_natural_pair_source"
REG = ROOT / "references/dictionary_natural_pair_source_protocol.md"
CUES = re.compile(
    r"\b(?:named (?:after|for|in hono[u]?r of|in reference to)|takes? (?:its|their|his|her) name from|(?:its|the) name (?:comes|came|derives|derived|refers|referred|alludes|alluded)|(?:so|thus) (?:named|called)|referr?ing to|in (?:reference|allusion) to|because|on account of|inspired by|coined (?:by|from|in)|the (?:name|term|word|sense|expression) (?:was|is|originated|arose|developed|comes|came|refers|originally)|(?:name|sense) (?:arose|developed|derives|was extended)|hence the (?:name|term)|named in memory of)\b",
    re.I,
)
FINITE = re.compile(
    r"\b(?:am|is|are|was|were|becomes?|became|have|has|had|do|did|does|can|could|may|might|will|would|should|must|refers?|referred|denotes?|describes?|means|meant|comes|came|takes|took|gives|gave|derives?|derived|originates?|originated|arose|appears?|appeared|suggests?|suggested|relates?|relies|retains?|resembles?|reflects?|called|coined|used|introduced|applied|alludes?|dates?|spread|changed|extended|developed|found|wrote|called|named|known|adopted|published|popularized|produced|lived|worked|served|made|led|used|spoke|began|grew|died|held|replaced|referred|occurs?|said|says|formed|thought|believed|claims?|claimed|invented|created|called|contains?)\b",
    re.I,
)
END = re.compile(r"""[.!?]+[”"'’\)\]]*(?=\s|$)""")
ABBREV = re.compile(
    r"(?i)(?:\b(?:e\.g|i\.e|cf|etc|viz|esp|lit|fig|c|ca|fl|dr|mr|mrs|ms|st|rev|prof|vol|no)|\b[A-Z]|(?:\b[A-Z]\.)+[A-Z])\.$",
    re.I,
)
TOKEN = re.compile(r"[a-z]+")
TOPICS = {
    "people": "person people surname given king queen emperor saint god goddess greek roman biblical hero ruler dynasty family poet writer composer character author inventor scientist actor engineer",
    "place": "city town village river island mountain region province county street district location land country capital settlement lake coast forest geographical geographic place",
    "life": "genus species taxonomic taxonomy plant animal bird flower tree leaf mouse fish fruit insect mammal butterfly beetle tail seed orchid habitat color colour nameplate plumage",
    "shape": "shape form appearance resemblance resembles colour color red blue yellow white black round sharp pointed pattern stripes resembling",
    "speech": "sound pronunciation dialect accent speech spoken vowel consonant spelling pronounced rhyme rhyming onomatopoeia orthography",
    "arts": "novel poem play song story film book title series literary musical fiction fictional mythology legend myth comic character",
    "work": "profession trade occupation job craft tool machine engine instrument industrial device workers technology process manufacturing",
    "war": "military army battle war naval soldiers regiment officer troops ship navy weapon",
    "food": "meal dish drink beer liquor bread cheese meat fruit food recipe cuisine cooking wine",
    "thought": "religion church christian biblical religious political government law legal party movement philosophy theory concept",
    "games": "game sport ball playing player team chess baseball football card",
    "science": "chemical chemistry physics mathematical mathematics molecule element mineral metal astronomy astronomical planet science scientific star fossil",
}
TOPICS = {k: set(v.split()) for k, v in TOPICS.items()}
STOP = set(
    """the and for that this with was were from which word words term terms name names named meaning means sense originally first later after before originally because other these those form forms their them have been also used uses such into some whom there where about than both only more most when then possibly perhaps seems known called came comes old middle new early modern english french german greek latin dutch italian spanish borrowing borrowed derived derivation cognate origin word's its thus said reference referring allusion account likely probably itself himself herself being however according common usually particular use used through similar same another between phrase based became given today attested century centuries ultimately originally source found called meaning various commonly sometimes often uncertain unknown etymology language attestation evidence""".split()
) | set.union(*TOPICS.values())


def h(text):
    return sha256(text.encode()).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def filehash(path):
    with path.open("rb") as f:
        d = sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def records(path):
    if path.name.endswith(".json"):
        yield from json.loads(path.read_bytes())
    else:
        with (gzip.open if path.suffix == ".gz" else open)(
            path, "rt", encoding="utf8"
        ) as f:
            yield from map(json.loads, f)


def protected():
    heads, raw_hashes, texts, old_targets = set(), set(), set(), set()
    inputs = {}

    def rows(path):
        inputs[str(path.relative_to(ROOT))] = filehash(path)
        yield from records(path)

    for row in rows(CORPUS / "origin_reasons/locators.jsonl"):
        heads.add(norm(row["head"]))
        raw_hashes.add(row["source_sha"])
    for path in [
        CORPUS / "origin_sentences/pages.json",
        *(
            ROOT / "artifacts" / s
            for s in (
                "grounded_ink_eval/inputs/pages.json",
                "attested_openings/inputs/pages.json",
                "visual_boundary_origins/inputs.json",
            )
        ),
    ]:
        for row in rows(path):
            heads.add(norm(row["head"]))
            texts.add(h(norm(row["source"])))
    for row in rows(CORPUS / "origin_sentences/reviews.json"):
        if row["reviewer_accepted"]:
            old_targets.add(h(norm(" ".join(row["sentences"]))))
    for row in rows(CORPUS / "pictured_parts/en.jsonl.gz"):
        if row["split"] == "test":
            heads.add(norm(row["word"]))
    for row in rows(ROOT / "artifacts/pictured_origin_prose_v1/held.jsonl.gz"):
        heads.add(norm(row["head"]))
        texts.add(h(norm(row["text"])))
    return heads, raw_hashes, texts, old_targets, inputs


def split_spans(text):
    spans = []
    start = 0
    for end in END.finditer(text):
        if ABBREV.search(text[max(start, end.end() - 10) : end.end()]):
            continue
        while start < end.end() and text[start].isspace():
            start += 1
        spans.append((start, end.end()))
        start = end.end()
    return spans


def window(text):
    if not 8 <= len(text.split()) <= 160:
        return None
    spans = split_spans(text)
    for j in range(len(spans) - 1):
        offsets = spans[j : j + 2]
        group = [text[a:b] for a, b in offsets]
        if not all(
            4 <= len(s.split()) <= 50
            and re.match(r"""^[“"'(‘]*[A-Z]""", s)
            and FINITE.search(s)
            for s in group
        ):
            continue
        if sum(len(s.split()) for s in group) > 75 or not CUES.search(" ".join(group)):
            continue
        whole = not (text[: offsets[0][0]].strip() or text[offsets[-1][1] :].strip())
        selective = any(
            len(text[a:b].split()) >= 4 for a, b in (spans[:j] + spans[j + 2 :])
        )
        return (
            ("selective" if selective else "whole" if whole else "residual"),
            offsets,
            group,
        )
    return None


def features(head, group):
    tokens = set(TOKEN.findall(norm(" ".join(group))))
    topics = {k for k, v in TOPICS.items() if v & tokens}
    content = {w for w in tokens - STOP - set(TOKEN.findall(norm(head))) if len(w) >= 4}
    return topics, content


def mentioned(head, group):
    return (
        re.search(r"(?<!\w)" + re.escape(norm(head)) + r"(?!\w)", norm(" ".join(group)))
        is not None
    )


def run():
    t = time.monotonic()
    assert filehash(SHARD) == SOURCE_SHA and not (OUT / "census.json").exists()
    heads, old_raw, old_text, old_pairs, pins = protected()
    parent = {}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    bytext = {}
    blocked = set()
    counts = Counter()
    for r in records(SHARD):
        head = norm(r["word"])
        text = r["text"]
        key = h(norm(text))
        parent.setdefault(head, head)
        a, b = sorted((root(head), root(bytext.setdefault(key, head))))
        parent[b] = a
        if head in heads or h(text) in old_raw or key in old_text:
            blocked.add(head)
            counts["prior_identity_rows"] += 1
        # Same normalized head hash definition as the dictionary-stream split.
        if int(h("etym-stream|" + head)[:16], 16) % 10 == 0:
            blocked.add(head)
            counts["dictionary_stream_reserved_head_rows"] += 1
        counts["release_rows"] += 1
    assert counts["release_rows"] == 384181
    del bytext
    denied = {root(a) for a in blocked}
    all_families = {root(a) for a in parent}
    reserved = {
        a
        for a in all_families - denied
        if int(h("natural-pair-reserve-v1|" + a)[:16], 16) % 5 == 0
    }
    candidates = []
    structural = Counter()
    for number, r in enumerate(records(SHARD)):
        head = r["word"]
        family = root(norm(head))
        if family in denied:
            counts["prior_reserved_component_rows"] += 1
            continue
        if family in reserved:
            counts["fresh_reserved_component_rows"] += 1
            continue
        counts["train_rows"] += 1
        text = r["text"]
        if 8 <= len(text.split()) <= 160:
            counts["length_eligible_train_rows"] += 1
        hit = window(text)
        if not hit:
            continue
        tier, spans, group = hit
        structural[tier] += 1
        key = h(norm(" ".join(group)))
        if key in old_pairs:
            counts["old_target_collision"] += 1
            continue
        source_sha = h(text)
        candidates.append(
            dict(
                row=number,
                head=head,
                sense=r["etymology_number"],
                family=h("family|" + family),
                source_sha256=source_sha,
                target_sha256=key,
                tier=tier,
                offsets=spans,
                order=h("natural-pair-order-v1|" + source_sha + "|" + norm(head)),
                group=group,
            )
        )
    families, pairs, chosen = set(), set(), []
    for rec in sorted(
        candidates, key=lambda r: (r["tier"] != "selective", r["order"], r["row"])
    ):
        if rec["family"] in families or rec["target_sha256"] in pairs:
            counts["repeated_family_or_target"] += 1
            continue
        families.add(rec["family"])
        pairs.add(rec["target_sha256"])
        chosen.append(rec)
    inv = defaultdict(list)
    feats = []
    for i, r in enumerate(chosen):
        topics, words = features(r["head"], r["group"])
        feats.append((topics, words))
        for topic in topics:
            for w in words:
                inv[topic, w].append(i)
    matched = Counter()
    for i, r in enumerate(chosen):
        topics, words = feats[i]
        best = None
        for j in {j for topic in topics for w in words for j in inv[topic, w]} - {i}:
            f = chosen[j]
            if mentioned(r["head"], f["group"]) or mentioned(f["head"], r["group"]):
                continue
            other = feats[j][1]
            rank = (
                -Fraction(len(words & other), len(words | other)),
                f["order"],
                f["row"],
            )
            if best is None or rank < best[0]:
                best = (rank, j)
        if best:
            other = chosen[best[1]]
            r["foil_row"] = other["row"]
            r["shared_topics"] = sorted(topics & feats[best[1]][0])
            r["shared_content"] = sorted(words & feats[best[1]][1])
            matched[r["tier"]] += 1
    sample = sorted(
        (r for r in chosen if r["tier"] == "selective" and "foil_row" in r),
        key=lambda r: (h("natural-pair-audit-v1|" + r["source_sha256"]), r["row"]),
    )[:32]
    remaining = {r["row"]: r for r in chosen}
    assert len(remaining) == len(chosen)
    for i, r in enumerate(records(SHARD)):
        if i in remaining:
            a = remaining.pop(i)
            assert r["word"] == a["head"] and h(r["text"]) == a["source_sha256"]
            assert [r["text"][x:y] for x, y in a["offsets"]] == a["group"]
    assert (
        not remaining
        and sum(
            counts[k]
            for k in (
                "train_rows",
                "prior_reserved_component_rows",
                "fresh_reserved_component_rows",
            )
        )
        == counts["release_rows"]
    )
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)

        def write(name, value):
            (stage / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            )

        with (stage / "locators.jsonl").open("w") as dest:
            for r in sorted(chosen, key=lambda r: r["row"]):
                dest.write(
                    json.dumps(
                        {k: v for k, v in r.items() if k != "group"},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        write(
            "audit_roster.json",
            [
                dict(
                    row=r["row"],
                    foil_row=r["foil_row"],
                    source_sha256=r["source_sha256"],
                )
                for r in sample
            ],
        )
        write(
            "census.json",
            dict(
                counts=counts,
                release_heads=len(parent),
                release_families=len(all_families),
                blocked_families=len(denied),
                new_reserved_families=len(reserved),
                train_families=len(all_families - denied - reserved),
                structural_rows=structural,
                distinct_by_tier=Counter(r["tier"] for r in chosen),
                matched_by_tier=matched,
                distinct_foils=len({r["foil_row"] for r in chosen if "foil_row" in r}),
                distinct_selective_foils=len({r["foil_row"] for r in sample})
                if len(sample) == matched["selective"]
                else len(
                    {
                        r["foil_row"]
                        for r in chosen
                        if r["tier"] == "selective" and "foil_row" in r
                    }
                ),
                audited=len(sample),
                replayed_offsets=len(chosen) * 2,
                bindings=dict(
                    earlier_populations=pins,
                    shard_sha256=SOURCE_SHA,
                    registration_sha256=filehash(REG),
                    code_sha256=filehash(Path(__file__)),
                    locators_sha256=filehash(stage / "locators.jsonl"),
                    audit_roster_sha256=filehash(stage / "audit_roster.json"),
                ),
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                seconds=time.monotonic() - t,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
            ),
        )
        for n in ("locators.jsonl", "audit_roster.json", "census.json"):
            (stage / n).replace(OUT / n)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    run()
