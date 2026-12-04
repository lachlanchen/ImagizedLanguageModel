"""Count the words and distinctions retained by the text-only cue relay."""

from collections import Counter
import json
from pathlib import Path

from scripts.etym import tla_translation_data as data
from scripts.tla_lexical_cues import serialize

BASE = data.ROOT / "references/evidence/tla_lexical_cue_release"
OUT = data.ROOT / "references/evidence/tla_cue_relay_accounting"
NATIVE = "53a80c6f9cad60e1b03eb787248e50f7165fe495a7a71258376c562958f9b38c"


def coverage(rows):
    classes = Counter(serialize(r["context"]) for r in rows)
    return dict(
        sources=len(rows),
        words=sum(len(r["words"]) for r in rows),
        represented_words=sum(len(r["context"]) for r in rows),
        every_word_represented=sum(len(r["context"]) == len(r["words"]) for r in rows),
        empty_messages=classes["[]"],
        distinct_messages=len(classes),
        repeated_messages=sum(n > 1 for n in classes.values()),
        sources_in_repeated_messages=sum(n for n in classes.values() if n > 1),
        largest_message_class=max(classes.values(), default=0),
        lengths_utf8_bytes=sum(len(msg.encode()) * n for msg, n in classes.items()),
    )


def main():
    if data.file_hash(BASE / "freeze.json") != NATIVE:
        raise ValueError("Changed release")
    files = json.loads((BASE / "freeze.json").read_bytes())["files"]
    for n, h in files.items():
        if data.file_hash(BASE / n) != h:
            raise ValueError("Changed release " + n)
    result = dict(
        native_sha256=NATIVE,
        protocol_sha256=data.file_hash(
            data.ROOT / "references/tla_cue_relay_cost_protocol.md"
        ),
        script_sha256=data.file_hash(Path(__file__)),
        splits={},
    )
    plan = json.loads((BASE / "plan.json").read_bytes())["cases"]
    all_rows = []
    panel_rows = []
    for s in ("dev", "test"):
        rows = list(data.records(BASE / (s + ".cues.jsonl.gz")))
        ids = {c["id"] for c in plan[s]}
        p = [r for r in rows if r["id"] in ids]
        if len(p) != len(ids):
            raise ValueError("Missing or duplicate source")
        result["splits"][s] = dict(all=coverage(rows), panel=coverage(p))
        all_rows.extend(rows)
        panel_rows.extend(p)
    result["combined"] = dict(all=coverage(all_rows), panel=coverage(panel_rows))
    OUT.mkdir(exist_ok=True)
    path = OUT / "coverage.json"
    raw = data.dump(result) + b"\n"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Different existing count")
    if not path.exists():
        path.write_bytes(raw)
    print(json.dumps(result["combined"]))


if __name__ == "__main__":
    main()
