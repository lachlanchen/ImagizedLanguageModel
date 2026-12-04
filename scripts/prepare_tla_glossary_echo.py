"""Identify globally distinctive German cue words on the fixed Egyptian source panel."""

from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import unicodedata

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
EVIDENCE = ROOT / "references/evidence"
CENSUS = EVIDENCE / "tla_lexical_cue_release"
RESERVATION = EVIDENCE / "tla_glossary_assessment/reservation.json"
OUTPUT = EVIDENCE / "tla_glossary_echo"
PROTOCOL = ROOT / "references/tla_glossary_echo_protocol.md"
PROTOCOL_SHA = "551090a776d18d5d0af88efee79ac3b592a506ce15884018aa90e3109e4f28bd"
RESERVED_SHA = "b849c69aa0a5cadb4c19893c79e24b006f914121665eafa524b17d7633000515"
SIDES = ("context", "focal")
SPLITS = ("dev", "test")


def normalized(text):
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def runs(text):
    """Index every alphabetic run before filtering."""
    return [
        "".join(letters)
        for alpha, letters in groupby(normalized(text), str.isalpha)
        if alpha
    ]


def outside(text):
    close = {")": "(", "]": "[", "}": "{"}
    stack = []
    out = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
            out.append(" ")
        elif ch in close:
            if not stack or stack.pop() != close[ch]:
                return None
        elif not stack:
            out.append(ch)
    return None if stack else "".join(out)


def stop_words():
    assert native.file_hash(PROTOCOL) == PROTOCOL_SHA
    block = PROTOCOL.read_text().split("```text\n")[1].split("\n```")[0]
    return set(normalized(block).split())


def candidates(fields, stops, counts):
    found = set()
    for s in fields:
        counts["fields"] += 1
        visible = outside(s)
        if visible is None:
            counts["malformed_bracket_fields"] += 1
            continue
        counts["bracketed_alphabetic_runs_removed"] += len(runs(s)) - len(runs(visible))
        for word in runs(visible):
            if len(word) < 3:
                counts["short_runs"] += 1
            elif not all("LATIN" in unicodedata.name(c, "") for c in word):
                counts["non_latin_runs"] += 1
            elif word in stops:
                counts["stoplisted_runs"] += 1
            else:
                counts["accepted_runs_before_global_exclusion"] += 1
                found.add(word)
    return found


def inventory(item, source, stops):
    locations = {s: defaultdict(list) for s in SIDES}
    counts = {s: Counter() for s in SIDES}
    changed = []
    seen = set()
    for i, w in enumerate(source["words"], 1):
        assert w["position"] == i - 1
        wordings = {s: w[s + "_wording"] for s in SIDES}
        for s in SIDES:
            for word in candidates(wordings[s], stops, counts[s]):
                locations[s][word].append(i)
        if wordings["context"] != wordings["focal"]:
            changed.append(
                dict(
                    position=i,
                    word_slot=w["word"],
                    start=w["start"],
                    end=w["end"],
                    form_sha256=w["form_sha256"],
                    wording=wordings,
                )
            )
            seen.add(i)
    units = []
    for side, other in (SIDES, SIDES[::-1]):
        for word, positions in sorted(locations[side].items()):
            eligible = seen.intersection(positions)
            if not eligible:
                continue
            if word in locations[other]:
                counts[side]["changed_words_removed_by_other_global_list"] += 1
            else:
                units.append(
                    dict(
                        side=side,
                        word=word,
                        changed_positions=sorted(eligible),
                        all_side_positions=positions,
                    )
                )
    return dict(
        **{k: item[k] for k in ("id", "component", "split", "source", "row", "corpus")},
        changed_positions=changed,
        units=units,
        filter_counts=counts,
    )


def immutable(path, payload):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Changed artifact " + path.name)
    else:
        path.write_bytes(payload)


def save_json(path, obj):
    immutable(
        path,
        (
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode(),
    )


def write_ledger(path, rows):
    immutable(
        path, gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)
    )


def main():
    stops = stop_words()
    assert native.file_hash(RESERVATION) == RESERVED_SHA
    panel = json.loads(RESERVATION.read_bytes())
    cases = []
    for split in SPLITS:
        name = split + ".cues.jsonl.gz"
        assert native.file_hash(CENSUS / name) == panel["cue_files"][name]
        sources = {r["id"]: r for r in native.records(CENSUS / name)}
        for item in panel["cases"][split]:
            src = sources[item["id"]]
            assert (src["source"], src["component"]) == (
                item["source"],
                item["component"],
            )
            for side in SIDES:
                encoded = [
                    [w["position"] + 1, w[side + "_wording"]]
                    for w in src["words"]
                    if w[side + "_wording"]
                ]
                assert encoded == src[side] == item["cues"][side]
            row = inventory(item, src, stops)
            assert row["changed_positions"]
            cases.append(row)
    assert len(cases) == 32 and len({r["id"] for r in cases}) == 32
    OUTPUT.mkdir(exist_ok=True)
    write_ledger(OUTPUT / "inventory.jsonl.gz", cases)
    summary = {}
    for split in SPLITS:
        rows = [r for r in cases if r["split"] == split]
        counts = Counter(u["side"] for r in rows for u in r["units"])
        summary[split] = dict(
            sources=len(rows),
            sources_with_words=sum(bool(r["units"]) for r in rows),
            changed_positions=sum(len(r["changed_positions"]) for r in rows),
            changed_positions_with_words=sum(
                len({i for u in r["units"] for i in u["changed_positions"]})
                for r in rows
            ),
            units_by_side=counts,
        )
    save_json(
        OUTPUT / "inventory.json",
        dict(
            protocol_sha256=PROTOCOL_SHA,
            reservation_sha256=RESERVED_SHA,
            cue_files=panel["cue_files"],
            code_sha256=native.file_hash(__file__),
            ledger_sha256=native.file_hash(OUTPUT / "inventory.jsonl.gz"),
            unicode_version=unicodedata.unidata_version,
            stoplist_words=len(stops),
            summary=summary,
        ),
    )
    print(native.file_hash(OUTPUT / "inventory.json"), summary)


if __name__ == "__main__":
    main()
