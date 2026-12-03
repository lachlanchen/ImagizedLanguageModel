"""Check all natural-pair addresses and reconstruct the training components by graph traversal."""

from collections import defaultdict
import json
import os
from pathlib import Path
import resource

from scripts.etym import qualify_dictionary_natural_pairs as census


def verify():
    out = census.OUT
    files = ("locators.jsonl", "audit_roster.json", "training_audit.jsonl")
    locs, roster, audit = (list(census.records(out / name)) for name in files)
    got = json.loads((out / "census.json").read_bytes())
    pins = got["bindings"]
    assert census.filehash(census.SHARD) == pins["shard_sha256"] == census.SOURCE_SHA
    assert (
        census.filehash(out / files[0]) == pins["locators_sha256"]
        and census.filehash(out / files[1]) == pins["audit_roster_sha256"]
    )
    for name, digest in pins["earlier_populations"].items():
        assert census.filehash(census.ROOT / name) == digest
    assert pins["registration_sha256"] == census.filehash(census.REG) and pins[
        "code_sha256"
    ] == census.filehash(Path(census.__file__))
    byrow = {r["row"]: r for r in locs}
    assert (
        len(byrow)
        == len(locs)
        == len({r["family"] for r in locs})
        == len({r["target_sha256"] for r in locs})
    )
    old_heads, old_raw, old_sources, old_targets, _ = census.protected()
    byhead, bytext = defaultdict(set), defaultdict(set)
    raw_block = set()
    admitted = {}
    for row, source in enumerate(census.records(census.SHARD)):
        head = census.norm(source["word"])
        text = source["text"]
        norm_sha = census.h(census.norm(text))
        byhead[head].add(norm_sha)
        bytext[norm_sha].add(head)
        if census.h(text) in old_raw:
            raw_block.add(norm_sha)
        if row not in byrow:
            continue
        r = byrow[row]
        assert (
            r["head"] == source["word"]
            and r["sense"] == source["etymology_number"]
            and census.h(text) == r["source_sha256"]
        )
        (a, b), (c, d) = r["offsets"]
        assert 0 <= a < b <= c < d <= len(text) and not text[b:c].strip()
        group = [text[a:b], text[c:d]]
        assert (
            census.h(census.norm(" ".join(group))) == r["target_sha256"]
            and r["target_sha256"] not in old_targets
        )
        admitted[row] = (group, norm_sha)
    assert admitted.keys() == byrow.keys()
    for r in locs:
        seen_heads = set()
        seen_texts = set()
        todo = [census.norm(r["head"])]
        while todo:
            head = todo.pop()
            if head not in seen_heads:
                seen_heads.add(head)
                for t in byhead[head] - seen_texts:
                    todo.extend(bytext[t] - seen_heads)
                    seen_texts.add(t)
        assert seen_heads.isdisjoint(old_heads) and seen_texts.isdisjoint(
            old_sources | raw_block
        )
        assert all(
            int(census.h("etym-stream|" + head)[:16], 16) % 10 for head in seen_heads
        )
        family = min(seen_heads)
        assert (
            census.h("family|" + family) == r["family"]
            and int(census.h("natural-pair-reserve-v1|" + family)[:16], 16) % 5
        )
        if "foil_row" in r:
            f = byrow[r["foil_row"]]
            assert (
                f["family"] != r["family"] and f["target_sha256"] != r["target_sha256"]
            )
            t1, w1 = census.features(r["head"], admitted[r["row"]][0])
            t2, w2 = census.features(f["head"], admitted[f["row"]][0])
            assert (
                sorted(t1 & t2) == r["shared_topics"]
                and sorted(w1 & w2) == r["shared_content"]
                and r["shared_content"]
            )
    elastic = [r for r in locs if r["tier"] == "selective" and "foil_row" in r]
    order = sorted(
        elastic,
        key=lambda r: (
            census.h("natural-pair-audit-v1|" + r["source_sha256"]),
            r["row"],
        ),
    )
    keys = ("row", "foil_row", "source_sha256")
    assert (
        [{k: r[k] for k in keys} for r in order[:32]]
        == roster
        == [{k: r[k] for k in keys} for r in audit]
    )
    fields = (
        "two_grammatical_informative",
        "faithful_naming",
        "selective_context",
        "related_unsupported_foil",
    )
    for r in audit:
        assert (
            all(isinstance(r[k], bool) for k in (*fields, "passes"))
            and r["note"]
            and r["passes"] == all(r[k] for k in fields)
        )
    totals = {k: sum(r[k] for r in audit) for k in (*fields, "passes")}
    totals["grammatical_and_faithful"] = sum(
        r[fields[0]] and r[fields[1]] for r in audit
    )
    checks = dict(
        matched_family_count=len(elastic) >= 256,
        audit_quality=len(audit) == 32 and totals["passes"] >= 27,
        exact_offsets=True,
    )
    result = dict(
        qualifies=all(checks.values()),
        conditions=checks,
        counts=totals,
        reviewed=len(audit),
        passing_headwords=[byrow[r["row"]]["head"] for r in audit if r["passes"]],
        verified=dict(
            candidate_families=len(locs),
            offsets=2 * len(locs),
            unique_matched_selective=len(elastic),
            distinct_audited_foils=len({r["foil_row"] for r in audit}),
            protected_component_collisions=0,
            license="CC BY-SA 4.0; Wiktionary contributors via Wiktextract/Kaikki",
        ),
        sha256={n: census.filehash(out / n) for n in (*files, "census.json")},
        verifier_sha256=census.filehash(Path(__file__)),
    )
    dest = out / "qualification.json"
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if dest.exists():
        assert dest.read_text() == payload
    else:
        with dest.open("x") as file:
            file.write(payload)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    verify()
