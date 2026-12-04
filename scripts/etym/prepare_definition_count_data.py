"""Prepare the count-writer corpus exclusively from the original public FIT release."""

from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old

PUBLIC = old.PUBLIC.with_name("definition_count_data")
PRIVATE = old.PRIVATE.with_name("definition_count_data")
PROTOCOL = old.ROOT / "references/definition_count_data_protocol.md"
SPLITS = ("train", "dev", "test")
SOURCE_FIELDS = ("id", "group", "source", *ink.FIELDS)


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def line_hash(value):
    return old.digest(value.encode("utf8"))


def fold(group):
    bucket = int(line_hash("definition-count-v1|" + group), 16) % 10
    return ("dev", "test")[bucket] if bucket < 2 else "train"


def partition(original):
    assigned = {s: [] for s in SPLITS}
    membership = defaultdict(set)
    for row in original:
        split = fold(row["group"])
        senses = list(dict.fromkeys(row["definitions"]))
        old.check(
            senses and all(isinstance(t, str) and t for t in senses),
            "Invalid original target",
        )
        entry = {k: row[k] for k in SOURCE_FIELDS}
        entry["definitions"] = senses
        assigned[split].append(entry)
        for sense in senses:
            membership[sense].add(split)
    shared = {text: splits for text, splits in membership.items() if len(splits) > 1}
    retained = {s: [] for s in SPLITS}
    for split, rows in assigned.items():
        for row in rows:
            senses = [t for t in row["definitions"] if t not in shared]
            if senses:
                retained[split].append(dict(row, definitions=senses))
    return assigned, retained, shared


def panel(split, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["group"]].append(
            dict(id=row["id"], group=row["group"], ordinal=i, source=row["source"])
        )
    group_order = sorted(
        groups, key=lambda g: (line_hash(f"definition-count-panel-v1|{split}|{g}"), g)
    )
    return [
        min(
            groups[g],
            key=lambda row: (
                line_hash("definition-count-row-v1|" + row["id"]),
                row["id"],
            ),
        )
        for g in group_order[:16]
    ]


def populations(rows):
    return {
        "ids": {r["id"] for r in rows},
        "groups": {r["group"] for r in rows},
        "heads": {r["head"] for r in rows},
        "bases": {r["base"] for r in rows},
        "head_or_base": {r[k] for r in rows for k in ("head", "base")},
        "pngs": {r["source"] for r in rows},
        "targets": {t for r in rows for t in r["definitions"]},
        "base_glosses": {r["base_gloss"] for r in rows},
    }


def normalize(text):
    return tuple(re.findall("[a-z0-9]+", text.lower()))


def intersections(splits):
    inventory = {s: populations(rows) for s, rows in splits.items()}
    result = {}
    for a, b in combinations(SPLITS, 2):
        left, right = inventory[a], inventory[b]
        pair = {k: len(v & right[k]) for k, v in left.items()}
        pair["targets_vs_base_glosses"] = len(left["targets"] & right["base_glosses"])
        pair["base_glosses_vs_targets"] = len(left["base_glosses"] & right["targets"])
        for left_key, right_key, k in [
            ("targets", "targets", "targets_normalized"),
            ("targets", "base_glosses", "targets_vs_base_glosses_normalized"),
            ("base_glosses", "targets", "base_glosses_vs_targets_normalized"),
        ]:
            pair[k] = len(
                set(map(normalize, left[left_key]))
                & set(map(normalize, right[right_key]))
            )
        result[a + "_" + b] = pair
    return result


def stats(rows):
    return dict(
        rows=len(rows),
        distinct={k: len(v) for k, v in populations(rows).items()},
        alternatives=sum(len(r["definitions"]) for r in rows),
        multiple_senses=sum(len(r["definitions"]) > 1 for r in rows),
    )


def write_rows(path, rows):
    raw = b"".join(encoded(row) + b"\n" for row in rows)
    path.write_bytes(gzip.compress(raw, mtime=0))


def prepare(pub, priv):
    manifest = old.manifest()
    data_hash = manifest["files"]["fit.jsonl.gz"]
    before, after, shared = partition(old.train())
    old.check(sum(map(len, before.values())) == 7754, "Wrong original FIT population")
    old.check(
        len({r["id"] for rows in before.values() for r in rows}) == 7754,
        "Duplicate original ID",
    )
    pairs = intersections(after)
    old.check(
        all(
            all(p[k] == 0 for k in ("ids", "groups", "head_or_base", "pngs", "targets"))
            for p in pairs.values()
        ),
        "Retained partitions intersect",
    )
    for rows in after.values():
        for row in rows:
            page = ink.source(*(row[k] for k in ink.FIELDS))
            old.check(
                old.digest(page) == row["source"], "Changed source page " + row["id"]
            )
    panels = {s: panel(s, after[s]) for s in old.SPLITS}
    (pub / "panel.json").write_text(json.dumps(panels, indent=2) + "\n")
    write_rows(pub / "train.jsonl.gz", after["train"])
    for s in old.SPLITS:
        write_rows(
            pub / (s + ".sources.jsonl.gz"),
            ({k: r[k] for k in SOURCE_FIELDS} for r in after[s]),
        )
        write_rows(
            priv / (s + ".references.jsonl.gz"),
            ({"id": r["id"], "definitions": r["definitions"]} for r in after[s]),
        )
    counts = {}
    for s in SPLITS:
        initial, final = before[s], after[s]
        assigned, retained = stats(initial), stats(final)
        counts[s] = dict(
            assigned=assigned,
            retained=retained,
            dropped_rows=len(initial) - len(final),
            removed_sense_links=assigned["alternatives"] - retained["alternatives"],
            rows_partially_pruned=sum(
                any(t in shared for t in r["definitions"])
                and any(t not in shared for t in r["definitions"])
                for r in initial
            ),
        )
    bindings = [
        Path(__file__).resolve(),
        PROTOCOL,
        Path(ink.__file__).resolve(),
        Path(old.__file__).resolve(),
        old.RECEIPT,
        old.PUBLIC / "fit.jsonl.gz",
        old.PUBLIC / "WORDNET-LICENSE.txt",
    ]
    receipt = dict(
        files={p.name: old.sha(p) for p in sorted(pub.iterdir())},
        private={p.name: old.sha(p) for p in sorted(priv.iterdir())},
        bindings={str(p.relative_to(old.ROOT)): old.sha(p) for p in bindings},
        old_public_fit_sha256=data_hash,
        credit=manifest["credit"],
        source_font_sha256=old.sha(Path(ink.FONTS["primary"])),
        upstream_rows=7754,
        assigned_intersections=intersections(before),
        retained_intersections=pairs,
        counts=counts,
        removed_distinct_definitions=len(shared),
        removed_membership=dict(
            Counter(",".join(s for s in SPLITS if s in v) for v in shared.values())
        ),
        removed_definitions_sha256=old.digest(encoded(sorted(shared))),
        verified_source_pngs=sum(map(len, after.values())),
        panel_groups={s: len(rows) for s, rows in panels.items()},
        scope="All new splits derive from previously published derivative FIT examples. The lexical sources and inherited family keys are shared with that study.",
    )
    (pub / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    with TemporaryDirectory(dir=PUBLIC.parent) as pub_tmp, TemporaryDirectory(
        dir=PRIVATE.parent
    ) as priv_tmp:
        pub, priv = Path(pub_tmp) / "public", Path(priv_tmp) / "references"
        pub.mkdir()
        priv.mkdir(mode=0o700)
        prepare(pub, priv)
        if PRIVATE.exists():
            old.check(
                {p.name: old.sha(p) for p in PRIVATE.iterdir()}
                == {p.name: old.sha(p) for p in priv.iterdir()},
                "Existing reference files differ",
            )
        else:
            priv.rename(PRIVATE)
        pub.rename(PUBLIC)
    print(old.sha(PUBLIC / "preparation.json"))


if __name__ == "__main__":
    main()
