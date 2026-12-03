"""Measure evidence for pronunciation spellings in the retained training notes."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import regex

from scripts.etym import prepare_duan_commentary as data


ROOT = data.ROOT
ZH = ROOT / "datasets/ilm_etym/zh"
PROTOCOL = ROOT / "references/duan_pronunciation_sources_protocol.md"
OUT = ROOT / "references/evidence/duan_pronunciation_sources"
HAN_PAIR = r"(\p{Script=Han}{2})"
SPELLING = regex.compile(HAN_PAIR + "切")
FIELD = regex.compile(HAN_PAIR + "切?")
SHORT_NOTE = regex.compile(HAN_PAIR + "切。[一二三四五六七八九十廿卅〇零兩百]+部。")


def field_spellings(value):
    values = [value] if isinstance(value, str) else value or []
    return {
        match[1]
        for item in values
        for part in re.split(r"[\s、，,；;/／。|]+", item)
        if (match := FIELD.fullmatch(part))
    }


def source_index(path, heads, unihan=False):
    index = defaultdict(set)
    for row in data.read_rows(path):
        if row["char"] in heads:
            value = row.get("readings", {}).get("fanqie") if unihan else row.get("fanqie")
            index[row["char"]].update(field_spellings(value))
    return index


def training_panel(roster, dictionaries):
    by_row = {entry["raw_row"]: entry for entry in roster}
    heads = list(dict.fromkeys(entry["char"] for entry in roster))
    next_head = dict(zip(heads, heads[1:] + heads[:1], strict=True))
    counts = Counter()
    cases = []
    for i, row in enumerate(data.read_rows(data.SOURCE)):
        if i not in by_row:
            continue
        entry = by_row[i]
        head = row["char"]
        if (head != entry["char"] or data.split_of(head) != "train"
                or entry["id"] != f"duan/{row['id']}"):
            raise ValueError("Training entry identity mismatch")
        for item in entry["notes"]:
            ident = item["id"]
            parent, ordinal = ident.rsplit("/note/", 1)
            if parent != entry["id"]:
                raise ValueError("Training note identity mismatch")
            note = row["notes"][int(ordinal)]
            text = data.normalize(note["note"])
            targets = set(SPELLING.findall(text))
            counts["retained_notes"] += 1
            if len(targets) != 1:
                counts["multiple_spellings" if targets else "no_spelling"] += 1
                continue
            clause = data.normalize(note["text"])
            donor = next_head[head]
            candidates = {"lemma": set(SPELLING.findall(clause))}
            for name, index in dictionaries.items():
                candidates[name] = index[head]
                candidates["exchanged_" + name] = index[donor]
            for prefix in ("", "exchanged_"):
                candidates[prefix + "union"] = candidates[prefix + "shuowen"] | candidates[prefix + "unihan"]
            cases.append(dict(
                id=ident, head=head, exchanged_head=donor, target=targets.pop(),
                exact_short_note=bool(SHORT_NOTE.fullmatch(text)),
                sources={k: sorted(v) for k, v in candidates.items()},
            ))
    if counts["retained_notes"] != 9710 or len(cases) + counts["multiple_spellings"] + counts["no_spelling"] != 9710:
        raise ValueError("Incomplete training census")
    return counts, cases


def summarize(cases):
    summary = {}
    for field in cases[0]["sources"]:
        counts, heads = Counter(), defaultdict(set)
        for case in cases:
            options = case["sources"][field]
            cardinality = {0: "missing", 1: "unique"}.get(len(options), "ambiguous")
            keys = [cardinality]
            if case["target"] in options:
                keys.append("matched")
                if len(options) == 1:
                    keys.append("uniquely_matched")
            for key in keys:
                counts[key] += 1
                heads[key].add(case["head"])
        summary[field] = {k: dict(notes=counts[k], heads=len(heads[k])) for k in
                          ("missing", "unique", "ambiguous", "matched", "uniquely_matched")}
    return summary


def main():
    if OUT.exists():
        raise FileExistsError(f"Already published: {OUT}")
    roster_path = data._bound("train.sources.jsonl.gz")
    roster = list(data.read_rows(roster_path))
    heads = {row["char"] for row in roster}
    paths = {name: ZH / (name + ".jsonl.gz") for name in ("shuowen", "unihan")}
    indexes = {name: source_index(p, heads, name == "unihan") for name, p in paths.items()}
    if data.hashfile(data.SOURCE) != data.SOURCE_HASH:
        raise ValueError("Duan source has changed")
    counts, cases = training_panel(roster, indexes)
    summary = summarize(cases)
    gates = {}
    for name in paths:
        same = summary[name]["uniquely_matched"]
        exchanged = summary["exchanged_" + name]["matched"]["notes"]
        gates[name] = same["heads"] >= 200 and same["notes"] >= .7 * len(cases) and exchanged < .05 * len(cases)
    files = [*paths.values(), roster_path, PROTOCOL, data.SOURCE, Path(__file__).resolve()]
    disagreements = 0
    for case in cases:
        shuowen = case["sources"]["shuowen"]
        unihan = case["sources"]["unihan"]
        if shuowen and unihan and shuowen != unihan:
            disagreements += 1
    result = dict(
        split="train", counts=dict(counts), eligible_notes=len(cases),
        eligible_heads=len({c["head"] for c in cases}),
        spelling_and_division_only=sum(c["exact_short_note"] for c in cases),
        fields_disagree_on_present_sets=disagreements,
        summary=summary, passes=gates, sha256={str(p.relative_to(ROOT)): data.hashfile(p) for p in files},
    )
    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        ledger = stage / "training_cases.jsonl.gz"
        data.write_gzip(ledger, map(data.line, cases))
        result["ledger_sha256"] = data.hashfile(ledger)
        (stage / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        stage.rename(OUT)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
