"""Measure the extra attainable dictionary wording from visible source words on FIT."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data


MAX_SOURCE = 96
MAX_WORDS = 47
OUT = data.ROOT / "references/evidence/derivative_family_support"


def digest(raw):
    return sha256(raw).hexdigest()


def audit(rows):
    # Distinct-family membership and independent token-frequency subtraction
    # answer the same question for every occurrence.
    families = defaultdict(set)
    totals = Counter()
    local = defaultdict(Counter)
    for row in rows:
        for definition in row["definitions"]:
            words = definition.split()
            if 0 < len(words) <= MAX_WORDS:
                for word in words:
                    families[word].add(row["group"])
                local[row["group"]].update(words)
                totals.update(words)
    counts = Counter(rows=len(rows), families=len(local))
    gained_groups = set()
    results = []
    example = None
    for row in rows:
        group = row["group"]
        pictured = " ".join(row[k] for k in ink.FIELDS).split()[:MAX_SOURCE]
        source = set(pictured)
        senses = []
        for index, definition in enumerate(row["definitions"]):
            words = definition.split()
            bank = [bool(families[w] - {group}) for w in words]
            if bank != [totals[w] > local[group][w] for w in words]:
                raise ValueError("Cross-family token and membership recounts disagree")
            plus = [old or w in source for old, w in zip(bank, words)]
            n = len(words)
            base_edits = n - min(MAX_WORDS, sum(bank))
            copy_edits = n - min(MAX_WORDS, sum(plus))
            rec = dict(index=index, words=n, bank=sum(bank), copy=sum(plus),
                       bank_min_edits=base_edits, copy_min_edits=copy_edits)
            senses.append(rec)
            counts.update(senses=1, word_occurrences=n, bank_words=sum(bank), copy_words=sum(plus),
                          too_long=int(n > MAX_WORDS), bank_min_edits=base_edits,
                          copy_min_edits=copy_edits, bank_exact_senses=int(base_edits == 0),
                          copy_exact_senses=int(copy_edits == 0))
        old = any(r["bank_min_edits"] == 0 for r in senses)
        new = any(r["copy_min_edits"] == 0 for r in senses)
        counts.update(bank_exact_rows=int(old), copy_exact_rows=int(new))
        if new and not old:
            gained_groups.add(group)
            if example is None:
                index = next(r["index"] for r in senses if r["copy_min_edits"] == 0)
                raw = ink.source(*(row[k] for k in ink.FIELDS))
                fields = ink.read_source(raw)
                if digest(raw) != row["source"] or any(fields[k] != row[k] for k in ink.FIELDS):
                    raise ValueError("Detached example")
                gold = row["definitions"][index]
                example = dict(id=row["id"], group=group, source=row["source"], **fields,
                               definition=gold, addresses=row["addresses"][index],
                               copied_words=[w for w in gold.split() if not families[w] - {group}])
        results.append(dict(id=row["id"], group=group, senses=senses))
    counts["newly_reachable_families"] = len(gained_groups)
    return counts, results, example


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    rows = list(data.train())
    counts, results, example = audit(rows)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        payload = gzip.compress(b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n"
                                        for r in results), mtime=0)
        (stage / "rows.jsonl.gz").write_bytes(payload)
        protocol = data.ROOT / "references/derivative_family_support_protocol.md"
        report = dict(preparation_sha256=data.PREPARATION_SHA256,
                      fit_sha256=data.manifest()["files"]["fit.jsonl.gz"],
                      protocol_sha256=digest(protocol.read_bytes()),
                      implementation_sha256=digest(Path(__file__).read_bytes()),
                      ledger_sha256=digest(payload), counts=counts, first_newly_reachable=example)
        (stage / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        if example:
            (stage / "source.png").write_bytes(ink.source(*(example[k] for k in ink.FIELDS)))
        stage.rename(OUT)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
