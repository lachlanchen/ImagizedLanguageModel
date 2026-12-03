"""Freeze the registered source-only dictionary roster before inference."""

from collections import Counter
import json
import os
from urllib.parse import quote

from scripts.etym import qualify_dictionary_natural_pairs as census
from scripts import evaluate_visual_boundary_origins as earlier
from scripts.evaluate_visual_clause_split import check, load, write_json

ROOT = census.ROOT
OUT = ROOT / "references/evidence/discourse_fresh_origins"
WORK = ROOT / "artifacts/discourse_fresh_origins"
REG = ROOT / "references/discourse_fresh_origins_protocol.md"
REG_HASH = "e8b7a628148fbc5b03faeb0afb0f6ae2286a3761e2e72af6a3b80da603b944d4"
CENSUS_HASH = "553cf67c1c1ea3ad1d760c7a8af4a58c0ecf2880ad59c5672c2b4aecf8f1b97b"
PREFIX = "fresh-terminal-meaning-v1|"
LICENSE = "English Wiktionary contributors via Kaikki/Wiktextract. CC BY-SA 4.0. Source text rendered as pages; retrieved passages and machine revisions derived from those pages."
h, norm = census.h, census.norm


def ranked_candidates():
    check(REG, REG_HASH)
    public = census.OUT
    check(public / "census.json", CENSUS_HASH)
    plan = load(public / "census.json")
    bindings = plan["bindings"]
    check(census.SHARD, bindings["shard_sha256"])
    check(public / "locators.jsonl", bindings["locators_sha256"])
    heads, raw, paragraphs, _, earlier_pins = census.protected()
    if earlier_pins != bindings["earlier_populations"]:
        raise ValueError("Earlier assessment populations changed")
    train = list(census.records(public / "locators.jsonl"))
    training_families = {r["family"] for r in train}
    if len(training_families) != 659:
        raise ValueError("Incomplete training-family mask")
    forbidden_text = {r[k] for r in train for k in ("source_sha256", "target_sha256")}
    parent, by_paragraph, blocked = {}, {}, set()

    def root(head):
        while head != parent[head]:
            parent[head] = parent[parent[head]]
            head = parent[head]
        return head

    for row in census.records(census.SHARD):
        head, paragraph = norm(row["word"]), row["text"]
        key = h(norm(paragraph))
        parent.setdefault(head, head)
        a, b = sorted((root(head), root(by_paragraph.setdefault(key, head))))
        parent[b] = a
        if (
            head in heads
            or h(paragraph) in raw
            or key in paragraphs
            or int(h("etym-stream|" + head)[:16], 16) % 10 == 0
        ):
            blocked.add(head)
    del by_paragraph
    denied = {root(x) for x in blocked}
    reserved = {
        x
        for x in parent
        if x == root(x)
        and x not in denied
        and int(h("natural-pair-reserve-v1|" + x)[:16], 16) % 5 == 0
    }
    if (
        len(reserved) != plan["new_reserved_families"]
        or len(denied) != plan["blocked_families"]
    ):
        raise ValueError("Could not reproduce reserved population")
    if training_families & {h("family|" + x) for x in reserved}:
        raise ValueError("Training and evaluation families intersect")
    candidates = []
    for i, row in enumerate(census.records(census.SHARD)):
        head, source = row["word"], row["text"]
        key, normalized = norm(head), norm(source)
        family = root(key)
        if (
            family not in reserved
            or not key
            or not 15 <= len(source.split()) <= 80
            or not earlier.MARK.search(" ".join(source.split()))
        ):
            continue
        if h(source) in forbidden_text or h(normalized) in forbidden_text:
            continue
        candidates.append(
            dict(
                order=h(PREFIX + key + "\n" + normalized),
                row=i,
                head=head,
                sense=row.get("etymology_number"),
                source=source,
                source_sha256=h(source),
                normalized_source_sha256=h(normalized),
                family=h("family|" + family),
            )
        )
    return sorted(candidates, key=lambda r: (r["order"], r["row"])), len(reserved)


def select():
    rows, reserved = ranked_candidates()
    for p in (earlier.FIT_ROWS, earlier.TRAIN):
        check(p, earlier.PINS[p])
    wiki, nwiki = earlier.wiki_exclusions()
    manifest = ROOT / "references/evidence/discofuse_paired_writer/manifest.json"
    check(manifest, "4af455aa29be725cda15a50f562933c2d23c96685b4ad4b527f9b763dba8c9bf")
    pins = load(manifest)["files"]
    hashes = {r["normalized_source_sha256"] for r in rows}
    hits = set()
    counts = Counter()
    for split, expected in (("train", 1_000_000), ("dev", 1024)):
        name = split + ".locators.jsonl.gz"
        path = ROOT / "artifacts/discofuse_paired_writer/data" / name
        check(path, pins[name])
        for r in census.records(path):
            hits.update(hashes.intersection(r[5:7]))
            counts[split] += 1
        if counts[split] != expected:
            raise ValueError("Missing DiscoFuse locators")
    selected, families = [], set()
    for r in rows:
        if (
            r["normalized_source_sha256"] in wiki
            or r["normalized_source_sha256"] in hits
        ):
            continue
        if r["family"] in families:
            continue
        if not all(
            earlier.visible(c) for c in set(r["head"] + r["source"]) if not c.isspace()
        ):
            continue
        families.add(r["family"])
        r["url"] = "https://en.wiktionary.org/wiki/" + quote(
            r["head"].replace(" ", "_"), safe=""
        )
        selected.append(r)
        if len(selected) == 24:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "sources.json"
    if dest.exists():
        raise FileExistsError(dest)
    write_json(
        dest,
        dict(
            protocol_sha256=REG_HASH,
            census_sha256=CENSUS_HASH,
            source_sha256=census.SOURCE_SHA,
            release_row_base=0,
            attribution=LICENSE,
            license="https://creativecommons.org/licenses/by-sa/4.0/",
            reserved_families=reserved,
            pre_optical_candidates=len(rows),
            wikisplit_training_rows=nwiki,
            discofuse_compared=dict(counts),
            candidate_wikisplit_matches=len(hashes & wiki),
            candidate_discofuse_matches=len(hits),
            prefix=PREFIX,
            sources=selected,
        ),
    )
    print(
        json.dumps(
            dict(selected=len(selected), reserved=reserved, candidates=len(rows))
        )
    )


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU core")
    select()
