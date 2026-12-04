"""Census of unindexed English derivatives with clean families and a WordNet base."""

from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
from zipfile import ZipFile

from scripts.audit_derivative_head_exposure import old_index, word
from scripts.etym import affix_definition_data as data
from scripts.etym import prepare_affix_definitions as prep

ROOT = data.ROOT
EDITION = ROOT / "datasets/ilm_etym"
PUBLIC = ROOT / "references/evidence/derivative_novel_gloss"
PROTOCOL = ROOT / "references/derivative_novel_gloss_protocol.md"
TAG = "derivative-novel-gloss-witness-v1"


def first_base_definitions():
    first = {}
    usable = set()
    with ZipFile(prep.WN) as z:
        for pos in ("noun", "verb", "adj", "adv"):
            records = z.read("wordnet/data." + pos)
            for line in z.read("wordnet/index." + pos).splitlines():
                if line.startswith(b" "):
                    continue
                fields = line.decode("ascii").split()
                key = fields[0]
                if key in first:
                    continue
                offset = fields[-int(fields[2])]
                n = int(offset)
                record = records[n : records.index(b"\n", n)]
                data.check(
                    record.startswith(offset.encode() + b" "), "Wrong WordNet address"
                )
                definition = prep.definition(record.split(b" | ", 1)[1].decode("utf8"))
                first[key] = (pos, offset)
                if prep.usable(definition):
                    usable.add(key)
    return first, usable


def run():
    data.check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    manifest = json.loads((EDITION / "MANIFEST.json").read_bytes())["files"]
    bindings = {}

    def bind(p, expected=None):
        digest = data.sha(p)
        data.check(expected is None or digest == expected, "Changed " + p.name)
        bindings[str(p.relative_to(ROOT))] = digest

    bind(PROTOCOL, "7db3399c2899ef24d1a38552b9f009c2d18efcdf82a818ff5ac906d91e0ab268")
    bind(prep.WN, prep.PINS[prep.WN])
    bind(EDITION / "MANIFEST.json")
    tables = (
        "words.jsonl.gz",
        "etymology_text_00.jsonl.gz",
        "affixes.jsonl.gz",
        "morphemes.tsv",
    )
    for rel in ["sources.json", *["en/" + name for name in tables]]:
        bind(EDITION / rel, manifest[rel]["sha256"])
    bind(data.RECEIPT, data.PREPARATION_SHA256)
    prior = ROOT / "references/evidence/derivative_head_exposure/result.json"
    bind(prior, "7d508d2fb465209999e9a7197f6c84baf749d6ef2493da738a865a802f5ada5d")
    for p, h in json.loads(prior.read_bytes())["bindings"].items():
        if p in (
            "artifacts/word_graph_v1/corpus.json",
            "artifacts/word_graph_v1/historic.npz",
            "scripts/audit_derivative_head_exposure.py",
        ):
            bind(ROOT / p, h)
    for p in (
        Path(__file__).resolve(),
        ROOT / "scripts/etym/build_en.py",
        Path(prep.__file__),
    ):
        bind(p)
    schema = {}
    links = defaultdict(list)
    for table in tables[:3]:
        keys = Counter()
        sense_fields = Counter()
        records = 0
        with gzip.open(EDITION / "en" / table, "rb") as stream:
            for records, line in enumerate(stream, 1):
                r = json.loads(line)
                keys.update(r.keys())
                sense_fields["rows_with_ancestor_gloss"] += any(
                    a.get("gloss") for a in r.get("ancestry", [])
                )
                if table != "words.jsonl.gz":
                    continue
                parts = r.get("morphemes", [])
                kinds = [p["kind"] for p in parts]
                if kinds == ["prefix", "base"]:
                    affix, base = parts
                elif kinds == ["base", "suffix"]:
                    base, affix = parts
                else:
                    continue
                key = prep.relation(
                    r["word"], base["form"], affix["form"], affix["kind"]
                )
                if key:
                    links[key].append((records, r["etymology_number"], tuple(r["pos"])))
        data.check(records == manifest["en/" + table]["records"], "Incomplete " + table)
        schema[table] = dict(records=records, field_counts=dict(keys), **sense_fields)
    with (EDITION / "en/morphemes.tsv").open() as fp:
        tsv = csv.DictReader(fp, delimiter="\t")
        schema["morphemes.tsv"] = dict(
            fields=tsv.fieldnames, records=sum(1 for _ in tsv)
        )
    data.check(
        not (
            {"senses", "glosses", "gloss", "definition", "definitions"}
            & schema[tables[0]]["field_counts"].keys()
        ),
        "A possible head sense field requires directed inspection",
    )
    data.check(
        set(schema[tables[1]]["field_counts"]) == {"word", "etymology_number", "text"},
        "Inspect changed etymology table",
    )
    data.check(
        "glosses" in schema[tables[2]]["field_counts"]
        and "etymology_number" not in schema[tables[2]]["field_counts"],
        "Inspect changed affix projection",
    )
    groups = prep.families(links)
    recognized, has_base_definition = first_base_definitions()
    all_sets = defaultdict(lambda: [0, 0, set(), set()])

    def count(name, key):
        rec = all_sets[name]
        rec[0] += 1
        rec[1] += len(links[key])
        rec[2].add(key[0])
        rec[3].add(groups[key[0]])

    old_text, old_ink, pointers, _, _ = old_index()
    denied = defaultdict(set)
    old_sources = 0
    for split in ["fit", "dev", "test"]:
        for r in data.train() if split == "fit" else data.inputs(split):
            old_sources += 1
            for w in (r["head"], r["base"]):
                data.check(
                    groups[w] == r["group"], "Different component reconstruction"
                )
                denied["current_9264"].add(groups[w])
    data.check(old_sources == 9264, "Prior cohort size differs")
    pointer_groups = set()
    for w, g in groups.items():
        native = word(w)
        for old_role in old_ink.get(native, {}):
            denied[old_role.split("/")[0]].add(g)
        data.check(
            old_text.get(w, {}).keys() <= old_ink.get(native, {}).keys(),
            "Literal/ink mismatch",
        )
        if native in pointers:
            pointer_groups.add(g)
    winner = None
    candidates = set()
    for key in links:
        head, base, affix = key
        count("typed_formation", key)
        if head in recognized:
            continue
        count("absent_from_four_head_indexes", key)
        if base not in recognized:
            continue
        count("also_base_indexed", key)
        if base not in has_base_definition:
            continue
        count("also_base_definition_usable", key)
        blocked = sorted(k for k, ids in denied.items() if groups[head] in ids)
        count("exposure/" + ("+".join(blocked) if blocked else "clean"), key)
        if blocked:
            continue
        candidates.add(head)
        rank = (data.digest(prep.compact([TAG, *key])), key)
        if winner is None or rank < winner:
            winner = rank
    counts = {
        k: dict(triples=n, attestations=a, heads=len(h), components=len(g))
        for k, (n, a, h, g) in all_sets.items()
    }
    forms = set()
    with gzip.open(EDITION / "en" / tables[2], "rb") as stream:
        for line in stream:
            r = json.loads(line)
            if r["form"] in candidates and r.get("glosses"):
                forms.add(r["form"])
    snapshot = json.loads((EDITION / "sources.json").read_bytes())["kaikki_en.jsonl"]
    first = {}
    if winner:
        rank, (head, base, affix) = winner
        first = dict(
            head=head,
            base=base,
            affix=affix,
            selection_sha256=rank,
            group=groups[head],
            word_rows=[
                dict(row=i, etymology_number=n, pos=p) for i, n, p in links[winner[1]]
            ],
            wordnet_base_first=recognized[base],
        )
    out = dict(
        counts=counts,
        strict_local_head_sense_triples=0,
        strict_local_head_sense_heads=0,
        eligible_head_matches_to_affix_only_gloss_records=len(forms),
        historical_pointer_matching_components=len(pointer_groups),
        original_acquisition=snapshot,
        raw_at_recorded_path=(ROOT / "data/etym/raw/kaikki_en.jsonl").is_file(),
        local_schema=schema,
        selected_original_entry=first,
        bindings=bindings,
        scope="Exact four-POS head-index absence, before WordNet morphological detachment. Denylists cover all pre-filter family members, the prior derivative cohort and both previous word-graph splits.",
    )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    prep.write(
        PUBLIC / "local.json",
        (json.dumps(out, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(json.dumps([counts, first, len(forms), len(pointer_groups)], indent=2))


if __name__ == "__main__":
    run()
