"""Check prior literal and 32px whole-word exposure for the derivative head-only study."""

from collections import Counter, defaultdict
from functools import cache
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ilm.visual_lm.word_derivation import picture, surface
from scripts.etym import affix_definition_data as data
from scripts.etym.dictionary_parts import typeface
from scripts.etym.dictionary_stream import tile
from scripts.fit_optical_word_derivation import CORPUS, HASH

ROOT = data.ROOT
OUT = ROOT / "references/evidence/derivative_head_exposure"
PROTOCOL = ROOT / "references/derivative_head_only_protocol.md"
SELECT = ROOT / "references/evidence/visual_derivative_assessment/reservation.json"
ROLES = ("head", "base")


def compact(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


@cache
def glyph(ch):
    array = tile(ch)
    data.check(
        array.shape == (32, 32) and array.dtype == np.uint8, "Wrong graph tile format"
    )
    return array.tobytes()


@cache
def word(text):
    return tuple(map(glyph, text))


def old_index():
    inventory_path = ROOT / "references/evidence/word_graph_v1/inventory.json"
    inventory = json.loads(inventory_path.read_bytes())
    data.check(
        data.sha(CORPUS) == inventory["corpus"] == HASH, "Changed original corpus"
    )
    rows = json.loads(CORPUS.read_bytes())["triples"]
    order = [tuple(r[k] for k in ("src", "head", "rel", "target")) for r in rows]
    data.check(
        order == sorted(set(order)), "Old triples lost canonical ordering or uniqueness"
    )
    data.check(
        Counter(r["src"] + "/" + r["split"] for r in rows) == inventory["triples"],
        "Incomplete old triples",
    )

    raw_path = CORPUS.with_name("historic.npz")
    with np.load(raw_path, allow_pickle=False) as historical:
        pointers = {}
        for key, raw in zip(historical["keys"], historical["ink"], strict=True):
            key = str(key)
            data.check(
                raw.dtype == np.uint8
                and raw.shape == (32, 32)
                and np.isin(raw, [0, 255]).all(),
                "Invalid historical image",
            )
            data.check(
                key == "@ink/" + sha(np.packbits(raw == 0).tobytes())
                and key not in pointers,
                "Historical image address mismatch",
            )
            pointers[key] = (raw.tobytes(),)
    data.check(len(pointers) == inventory["specimens"], "Incomplete specimen bank")
    by_text = defaultdict(dict)
    by_ink = defaultdict(dict)
    by_pointer = defaultdict(dict)
    counts = defaultdict(Counter)
    used = set()
    for i, r in enumerate(rows):
        split = r["split"]
        data.check(split in ("train", "development"), "Unexpected historical split")
        counts[split]["triples"] += 1
        for role in ("head", "target"):
            value = r[role]
            if value.startswith("@ink/"):
                data.check(
                    role == "target" and value in pointers,
                    "Dangling historical pointer",
                )
                used.add(value)
                by_pointer[pointers[value]].setdefault(split, i)
                counts[split]["image_pointer_targets"] += 1
            else:
                counts[split]["lexical_" + role] += 1
                key = f"{split}/{role}"
                by_text[value].setdefault(key, i)
                by_ink[word(value)].setdefault(key, i)
    data.check(used == set(pointers), "Unused or missing historical pointer")
    return by_text, by_ink, by_pointer, dict(counts), len(used)


def current_rows():
    selection = data.read(
        SELECT, "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
    )
    data.check(
        selection["preparation_sha256"] == data.PREPARATION_SHA256,
        "Mismatched source selection",
    )
    all_rows = []
    for split in ("fit", "dev", "test"):
        iterator = data.train() if split == "fit" else data.inputs(split)
        rows = []
        for r in iterator:
            new_id = sha(
                compact(["affix-definition-row-v1", r["head"], r["base"], r["affix"]])
            )
            data.check(new_id == r["id"], "Current source ID mismatch")
            bucket = int(r["group"], 16) % 10
            data.check(
                split == ("fit" if bucket < 8 else "dev" if bucket == 8 else "test"),
                "Wrong fold",
            )
            rows.append(
                {k: r[k] for k in ("id", "group", "head", "base", "source")}
                | {"split": split}
            )
        ids = [r["id"] for r in rows]
        data.check(ids == sorted(set(ids)), "Current source IDs unsorted or duplicated")
        if split != "fit":
            selected_path = SELECT.with_name(split + ".sources.jsonl.gz")
            expected = selection["bindings"][str(selected_path.relative_to(ROOT))]
            for i, (source, address) in enumerate(
                zip(rows, data.records(selected_path, expected), strict=True)
            ):
                data.check(
                    address["ordinal"] == i
                    and all(address[k] == source[k] for k in ("id", "group", "source")),
                    "Full assessment roster differs",
                )
            groups = defaultdict(list)
            for i, r in enumerate(rows):
                groups[r["group"]].append(i)

            def rank(tag, *keys):
                return sha(compact([tag, split, *keys]))

            panel = sorted(
                groups, key=lambda g: (rank("visual-derivative-component-v1", g), g)
            )[:24]
            for group, selected in zip(panel, selection["cases"][split], strict=True):
                i = min(
                    groups[group],
                    key=lambda j: (
                        rank("visual-derivative-source-v1", group, ids[j]),
                        ids[j],
                    ),
                )
                data.check(
                    (i, group, ids[i], rows[i]["source"], split)
                    == tuple(
                        selected[k]
                        for k in ("ordinal", "group", "id", "source", "split")
                    ),
                    "Panel selection differs",
                )
        all_rows.extend(rows)
    return all_rows


def write_once(path, raw):
    if path.exists():
        data.check(path.read_bytes() == raw, f"Existing {path.name} differs")
    else:
        with path.open("xb") as out:
            out.write(raw)


def run():
    data.check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    data.check(
        data.sha(PROTOCOL)
        == "451c4ebafefeff3446ddd64d62dda9c592a06b6eae2bff953b5e458a56ad4674",
        "Changed protocol",
    )
    by_text, by_ink, by_pointer, historical, n_pointers = old_index()
    rows = current_rows()
    hits = {}
    families = defaultdict(set)
    splits = defaultdict(set)
    owners = defaultdict(set)
    for r in rows:
        group = r["group"]
        splits[group].add(r["split"])
        for role in ROLES:
            w = r[role]
            owners[w].add(group)
            if w not in hits:
                native = word(w)
                data.check(
                    surface(picture(native)) == native,
                    "32px current word did not round trip",
                )
                hits[w] = {
                    match: dict(candidates.get(key, {}))
                    for match, candidates, key in (
                        ("literal", by_text, w),
                        ("ink", by_ink, native),
                    )
                }
                data.check(
                    hits[w]["literal"].keys() <= hits[w]["ink"].keys(),
                    "Lost literal optical match",
                )
            for previous in hits[w]["ink"]:
                families[group].add(previous)
    data.check(
        all(len(v) == 1 for v in owners.values()),
        "Current whole word crosses family in either role",
    )
    data.check(
        all(len(v) == 1 for v in splits.values()), "Current family crosses folds"
    )
    data.check(len({r["id"] for r in rows}) == len(rows), "ID crosses folds")
    colors = defaultdict(set)
    for w in owners:
        colors[word(w)].update(owners[w])
    data.check(
        all(len(v) == 1 for v in colors.values()),
        "Current 32px word crosses components",
    )

    ledgers = []
    summary = {}
    for split in ("dev", "test"):
        selected = [r for r in rows if r["split"] == split]
        group_counts = Counter()
        row_counts = Counter()
        role_counts = Counter()
        for g in {r["group"] for r in selected}:
            split_class = (
                "+".join(sorted({k.split("/")[0] for k in families[g]})) or "clean"
            )
            group_counts[split_class] += 1
        for i, r in enumerate(selected):
            direct = {role: hits[r[role]] for role in ROLES}
            pointers = {role: by_pointer.get(word(r[role]), {}) for role in ROLES}
            old = families[r["group"]]
            direct_roles = set()
            for role in ROLES:
                for match, lookup in direct[role].items():
                    for prev in lookup:
                        role_counts[f"{role}/{prev}/{match}"] += 1
                direct_roles.update(direct[role]["ink"])
            row_counts["clean" if not old else "excluded"] += 1
            row_counts["direct"] += bool(direct_roles)
            row_counts["inherited_only"] += bool(old and not direct_roles)
            row_counts["image_pointer_ink_match"] += any(pointers.values())
            row_counts["ink_only_extra_prior_role"] += any(
                d["ink"].keys() != d["literal"].keys() for d in direct.values()
            )
            group_label = "+".join(sorted({k.split("/")[0] for k in old})) or "clean"
            row_counts["group_prior/" + group_label] += 1
            ledgers.append(
                dict(
                    split=split,
                    ordinal=i,
                    id=r["id"],
                    group=r["group"],
                    clean=not old,
                    group_prior_roles=sorted(old),
                    direct=direct,
                    image_pointer=pointers,
                    ink_sha256={role: sha(b"".join(word(r[role]))) for role in ROLES},
                )
            )
        summary[split] = dict(
            rows=len(selected),
            groups=len({r["group"] for r in selected}),
            rows_by_exposure=dict(row_counts),
            groups_by_prior_split=dict(group_counts),
            direct_rows_by_current_role_prior_split_prior_role_match=dict(role_counts),
        )
    bindings = {
        str(path.relative_to(ROOT)): data.sha(path)
        for path in (
            Path(__file__).resolve(),
            PROTOCOL,
            CORPUS,
            CORPUS.with_name("historic.npz"),
            SELECT,
            data.RECEIPT,
            ROOT / "references/evidence/word_graph_v1/inventory.json",
            ROOT / "scripts/etym/dictionary_stream.py",
            ROOT / "scripts/etym/dictionary_parts.py",
            ROOT / "ilm/visual_lm/word_derivation.py",
        )
    }
    path = OUT / "rows.jsonl.gz"
    OUT.mkdir(exist_ok=True)
    write_once(
        path, gzip.compress(b"".join(compact(r) + b"\n" for r in ledgers), mtime=0)
    )
    result = dict(
        split_results=summary,
        old_triples=historical,
        historic_distinct_pointer_targets=n_pointers,
        previous_distinct_literal_surfaces=len(by_text),
        previous_distinct_native_surfaces=len(by_ink),
        fit_rows=sum(r["split"] == "fit" for r in rows),
        cross_current_split_components=0,
        current_head_base_literals_or_32px_forms_crossing_groups=0,
        verified_source_ids=len(rows),
        verified_original_panel_ids=48,
        bindings=bindings,
        font_sha256=data.sha(typeface(0, True)[0]),
        rows_sha256=data.sha(path),
        address="Zero-based triple ordinal in the sealed original word graph, first match per prior split and role.",
        scope="All whole head and textual target fields across all previous triple relations. Each native identity compares the complete ordered tuple of original 32px ink cells. A family is excluded for a match on either current role anywhere among its listed members. Image pointers are resolved and checked separately. Book text windows, substrings and unlisted family members fall outside this comparison.",
    )
    write_once(
        OUT / "result.json",
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(json.dumps(summary, indent=2))
    print(data.sha(OUT / "result.json"), data.sha(path))


if __name__ == "__main__":
    run()
