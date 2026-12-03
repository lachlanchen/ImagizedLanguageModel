"""Independently count the fixed TRAIN pairs from raw English text and tile aliases."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
import re

from scripts.etym import prepare_kaikki_chinese_senses as data
from scripts.etym import audit_kaikki_translation_cues as audit


def run():
    census = json.loads((audit.PUBLIC / "census.json").read_bytes())
    assert (
        data.native.hashfile(data.PUBLIC / "train.jsonl.gz")
        == census["training_raw_sha256"]
    )
    keys = json.loads(data._path("characters.json").read_bytes())
    raw = list(data.native.read_rows(data.PUBLIC / "train.jsonl.gz"))
    chars = defaultdict(set)
    for r in raw:
        for c in r["gloss"] + (r["translation"] or ""):
            chars[keys[c]].add(c)
    # A blocked alpha marker keeps all neighboring letters in the same rejected run.
    opt = {}
    for k, obs in chars.items():
        if any(c.isalpha() for c in obs):
            opt[k] = (
                next(iter(obs)).lower()
                if all(c.isascii() and c.isalpha() for c in obs)
                and len({c.lower() for c in obs}) == 1
                else "é"
            )
        else:
            opt[k] = " "
    aliases = [
        sorted(v)
        for v in chars.values()
        if len(v) > 1 and any(c.isascii() and c.isalpha() for c in v)
    ]
    stop = audit.stops()

    @lru_cache(None)
    def words(s, literal):
        text = s if literal else "".join(opt[keys[c]] for c in s)
        return {
            m[0].lower()
            for m in re.finditer(r"[^\W\d_]+", text)
            if len(m[0]) >= 3 and m[0].isascii()
        } - stop

    release = {
        frozenset(r["rows"])
        for r in data.native.read_rows(audit.PUBLIC / "pairs.jsonl.gz")
    }
    results = {}
    for literal in (False, True):
        groups = defaultdict(list)
        for r in raw:
            if r["translation"] is None:
                continue
            h = tuple(keys[c] for c in r["head"])
            g, t = words(r["gloss"], literal), words(r["translation"], literal)
            groups[h].append(
                (
                    r["id"],
                    tuple(keys[c] for c in r["gloss"]),
                    tuple(keys[c] for c in r["example"]),
                    g & t,
                    g | t,
                )
            )
        tally = Counter()
        qualifying = set()
        heads = set()
        pool = 0
        for h, rs in groups.items():
            pool += len({r[1] for r in rs}) >= 2
            for a, b in combinations(rs, 2):
                if a[1] == b[1] or a[2] == b[2]:
                    continue
                sides = bool(a[3] - b[4]) + bool(b[3] - a[4])
                tally[sides] += 1
                if sides == 2:
                    qualifying.add(frozenset((a[0], b[0])))
                    heads.add(h)
        if not literal:
            assert (
                qualifying == release
                and len(heads) == census["eligible_pictured_heads"]
            )
            assert {str(k): v for k, v in tally.items()} == census[
                "row_pairs_by_sides_with_exclusive_cue"
            ]
        results["transcript_only" if literal else "registered_tiles"] = dict(
            two_gloss_translated_heads=pool,
            qualifying_heads=len(heads),
            pair_counts_by_sides=dict(tally),
            extra_pair_ids_relative_to_release=len(qualifying - release),
            missing_pair_ids_relative_to_release=len(release - qualifying),
        )
    by_id = {r["id"]: r for r in raw}
    cue_conflicts = 0
    sides_without_literal_witness = 0
    for pair in data.native.read_rows(audit.PUBLIC / "pairs.jsonl.gz"):
        a, b = (by_id[i] for i in pair["rows"])
        for own, other, cues in zip((a, b), (b, a), pair["witnesses"], strict=True):
            own_shared = words(own["gloss"], True) & words(own["translation"], True)
            other_words = words(other["gloss"], True) | words(
                other["translation"], True
            )
            assert set(cues) <= own_shared
            cue_conflicts += len(set(cues) & other_words)
            sides_without_literal_witness += not bool(set(cues) - other_words)
    results.update(
        census_sha256=data.native.hashfile(audit.PUBLIC / "census.json"),
        english_reading_collisions=aliases,
        published_cues_also_found_on_opposing_raw_side=cue_conflicts,
        published_sides_without_any_exclusive_cue_in_raw_text=sides_without_literal_witness,
        scope="The transcript-only calculation is a post-hoc sensitivity check using source characters. It does not alter any eligibility, review or gate.",
    )
    audit.write_json(audit.PUBLIC / "raw_recount.json", results)
    return results


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
