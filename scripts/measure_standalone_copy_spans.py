"""Exact training-only word-image edit and copy-span ceilings."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os

from scripts.etym import prepare_verified_decontext as bank
from scripts.etym.audit_discourse_coverage import require, sha
from scripts.natural_reason_data import word
from scripts.train_standalone_sentence import text_regions


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/standalone_copy_span_ceiling"
PROTOCOL = ROOT / "references/standalone_copy_span_ceiling_protocol.md"
BANK_SHA = "c3e36d46e05577b86162125d81ab2bea6f4dd9d972150a98d15f01a85eee0dd0"


def copy_prefixes(fields, target):
    """Each prefix of the longest witness is itself a legal copy."""
    prefixes = []
    for j in range(len(target)):
        best = (0, None, 0)
        for name, field in fields.items():
            for start, value in enumerate(field):
                if value != target[j]:
                    continue
                length = 1
                while (
                    j + length < len(target)
                    and start + length < len(field)
                    and target[j + length] == field[start + length]
                ):
                    length += 1
                if length > best[0]:
                    best = (length, name, start)
        prefixes.append(best)
    return prefixes


def optimal(sentence, target, prefixes, *, copies_first):
    """Lexicographic shortest path on the two cursors, with source suffix minima."""
    n, m = len(sentence), len(target)
    # The tables use [target cursor][source cursor]. suffix[j][i] holds an
    # optimal source cursor a >= i for attaching the unchanged remainder.
    cost = [[None] * (n + 1) for _ in range(m + 1)]
    suffix = [[None] * (n + 1) for _ in range(m + 1)]
    step = [[None] * (n + 1) for _ in range(m + 1)]
    for j in range(m, -1, -1):
        for i in range(n, -1, -1):
            best = (0, 0) if (i, j) == (n, m) else None
            transition = None
            if i < n and j < m and sentence[i] == target[j]:
                best = cost[j + 1][i + 1]
                if best is not None:
                    transition = (i + 1, j + 1, "keep")
            if i < n:
                a = suffix[j][i + 1]
                if a is not None:
                    x, y = cost[j][a]
                    candidate = (x, y + 1) if copies_first else (x + 1, y)
                    if best is None or candidate < best:
                        best, transition = candidate, (a, j, "edit")
            limit = prefixes[j][0] if j < m else 0
            for b in range(j + 1, j + limit + 1):
                a = suffix[b][i]
                if a is None:
                    continue
                x, y = cost[b][a]
                candidate = (x + 1, y + 1)
                if best is None or candidate < best:
                    best, transition = candidate, (a, b, "edit")
            cost[j][i], step[j][i] = best, transition
            ahead = suffix[j][i + 1] if i < n else None
            if best is not None and (ahead is None or best <= cost[j][ahead]):
                suffix[j][i] = i
            else:
                suffix[j][i] = ahead

    if cost[0][0] is None:
        return None
    edits = []
    i = j = 0
    while i < n or j < m:
        a, b, action = step[j][i]
        if action == "edit":
            copied = None
            if j < b:
                _, name, start = prefixes[j]
                copied = [name, start, start + b - j]
            edits.append(dict(remove=[i, a], copy=copied))
        i, j = a, b
    counts = (len(edits), sum(e["copy"] is not None for e in edits))
    require(counts == (cost[0][0][::-1] if copies_first else cost[0][0]), "Path cost")
    return edits


def replay(fields, edits):
    sentence = fields["sentence"]
    out = []
    cursor = 0
    for edit in edits:
        lo, hi = edit["remove"]
        require(cursor <= lo <= hi <= len(sentence), "Invalid removal")
        out.extend(sentence[cursor:lo])
        copied = edit["copy"]
        if copied is None:
            require(lo < hi, "Empty edit")
        else:
            name, begin, end = copied
            require(0 <= begin < end <= len(fields[name]), "Invalid copy")
            out.extend(fields[name][begin:end])
        cursor = hi
    return tuple(out) + sentence[cursor:]


def digest(words):
    h = sha256()
    for w in words:
        h.update(len(w).to_bytes(8, "big"))
        h.update(w)
    return h.hexdigest()


def analyze(row):
    blank = Counter()

    def render(name, text):
        tokens = tuple(map(word, text.split()))
        blank[name] += tokens.count(b"")
        return tuple(w for w in tokens if w)

    ink = {k: render(k, v) for k, v in text_regions(row).items()}
    (target,) = row["targets"]
    target = render("target", target)
    # Intern exact bytes solely to accelerate the dynamic program. All replay
    # and surface-membership checks below use the original bytes.
    vocab = {
        w: i
        for i, w in enumerate(
            set(w for field in ink.values() for w in field) | set(target)
        )
    }
    fields = {k: tuple(vocab[w] for w in v) for k, v in ink.items()}
    sequence = tuple(vocab[w] for w in target)
    present = set(w for field in ink.values() for w in field)
    missing = [i for i, w in enumerate(target) if w not in present]
    prefixes = copy_prefixes(fields, sequence)
    plans = {}
    for name in ("min_edits", "min_copies"):
        edits = optimal(
            fields["sentence"], sequence, prefixes, copies_first=name == "min_copies"
        )
        require(
            (edits is None) == bool(missing),
            "Unbounded copyability contradicts word coverage",
        )
        if edits is None:
            plans[name] = None
            continue
        actual = replay(ink, edits)
        require(actual == target, "Rebuilt word-image sequence differs")
        plans[name] = dict(
            edits=edits,
            edit_count=len(edits),
            copy_count=sum(e["copy"] is not None for e in edits),
            replay_sha256=digest(actual),
        )
    s = bank.source(row)
    return dict(
        id=row["id"],
        category=row["annotations"][0]["category"],
        source_sha256=sha256(bank.encoded(s)).hexdigest(),
        target_text_sha256=bank.data.h(row["targets"][0]),
        field_ink_sha256={k: digest(v) for k, v in ink.items()},
        target_ink_sha256=digest(target),
        field_words={k: len(v) for k, v in ink.items()},
        target_words=len(target),
        empty_rendering_words=dict(blank),
        missing=[
            dict(index=i, word_sha256=sha256(target[i]).hexdigest()) for i in missing
        ],
        **plans,
    )


def summarize(rows):
    feasible = [r for r in rows if r["min_edits"] is not None]
    counts = Counter(r["min_edits"]["edit_count"] for r in feasible)
    copies = Counter(r["min_copies"]["copy_count"] for r in feasible)
    cases = {}
    for r in rows:
        key = (
            "absent_word"
            if r["missing"]
            else f"min_edits_{r['min_edits']['edit_count']}"
        )
        cases.setdefault(key, r["id"])
        if r["min_copies"] and r["min_copies"]["copy_count"] >= 2:
            cases.setdefault(f"min_copies_{r['min_copies']['copy_count']}", r["id"])
    return dict(
        inputs=len(rows),
        target_word_occurrences=sum(r["target_words"] for r in rows),
        all_words_present=len(feasible),
        any_absent=len(rows) - len(feasible),
        missing_word_occurrences=sum(len(r["missing"]) for r in rows),
        distinct_missing_word_images=len(
            {w["word_sha256"] for r in rows for w in r["missing"]}
        ),
        cumulative_edit_ceiling=[
            sum(n for k, n in counts.items() if k <= b) for b in range(3)
        ],
        minimum_edit_histogram=dict(counts),
        minimum_copy_histogram=dict(copies),
        first_cases=cases,
        replayed_plans=2 * len(feasible),
        empty_rendering_words=sum(
            sum(r["empty_rendering_words"].values()) for r in rows
        ),
    )


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    require(sha(bank.PUBLIC / "bank.jsonl") == BANK_SHA, "Unregistered input bank")
    rows = [analyze(row) for row in bank.samples("train")]
    require(
        Counter(r["category"] for r in rows) == {"DONE": 197, "UNNECESSARY": 90},
        "Wrong cohort",
    )
    require(len({r["id"] for r in rows}) == 287, "Duplicate ID")
    groups = {
        "changed": [r for r in rows if r["category"] == "DONE"],
        "identity": [r for r in rows if r["category"] == "UNNECESSARY"],
        "all": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as td:
        stage = Path(td)
        ledger = stage / "witnesses.jsonl.gz"
        bank.data.write_lines(ledger, rows)
        result = dict(
            bank_sha256=BANK_SHA,
            protocol_sha256=sha(PROTOCOL),
            census_sha256=sha(Path(__file__)),
            witness_file_sha256=sha(ledger),
            summaries={k: summarize(v) for k, v in groups.items()},
        )
        bank.publish(OUT / ledger.name, ledger.read_bytes())
        bank.publish(
            OUT / "result.json",
            (json.dumps(result, sort_keys=True, indent=2) + "\n").encode(),
        )
    print(json.dumps(result["summaries"]["changed"], sort_keys=True))


if __name__ == "__main__":
    main()
