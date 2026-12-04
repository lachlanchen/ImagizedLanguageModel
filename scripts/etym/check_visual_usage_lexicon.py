"""Verify licensed source locators and quantify Chinese-only phrase evidence."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.etym import visual_usage_lexicon as lex
from scripts.etym.prepare_duan_commentary import line, read_rows, write_gzip
from scripts.write_visual_usage import open_png

E = lex.ROOT / "references/evidence"
SOURCE = E / "kaikki_word_plan_inputs/sources.json"
ARCHIVE = E / "visual_usage_planner/pixels.zip"


def require_pin(path, sha):
    if lex.hashfile(path) != sha:
        raise ValueError(f"Changed input {path}")


def recount():
    targets = iter(read_rows(lex.EXTRA))
    want = next(targets, None)
    seen = 0
    with gzip.open(lex.src.DUMP, "rb") as original:
        for number, raw in enumerate(original, 1):
            if want is None:
                break
            if number != want["loc"][0]:
                continue
            row = json.loads(raw)
            while want and want["loc"][0] == number:
                idx = want["loc"][1]
                if (
                    lex.src.entry_head(row) != want["head"]
                    or lex.src.definition(row["senses"][idx]) != want["gloss"]
                    or lex.src.split(want["family"]) != "train"
                ):
                    raise ValueError(f"Unresolved original address {want['loc']}")
                seen += 1
                want = next(targets, None)
    if want is not None:
        raise ValueError("Source ended before the last locator")
    return seen


def check():
    pre = json.loads(lex.PREP.read_bytes())
    require_pin(lex.EXTRA, pre["extra_sha256"])
    require_pin(lex.src.DUMP, pre["source_sha256"])
    require_pin(
        SOURCE, "406ac804a9e927656fbeb46ae249b10b60f1dfe153478f21617d00e34cda3c0a"
    )
    require_pin(
        ARCHIVE, "1e899331a2028a10980932dd89536329902d1fcfdc9b890be4c036531849c28e"
    )
    n = recount()
    if n != pre["additional_pairs"]:
        raise ValueError("Wrong number of original addresses")
    bank = lex.Lexicon()
    cases = json.loads(SOURCE.read_bytes())["cases"]
    summaries = {arm: Counter() for arm in ("previous", "expanded")}
    examples = []
    first_added = None
    first_miss = None
    with ZipFile(ARCHIVE) as archive:

        def pic(h):
            blob = archive.read(h + ".png")
            if sha256(blob).hexdigest() != h:
                raise ValueError("Changed PNG")
            return open_png(blob)

        for c in cases:
            head = lex.src.read_strip(pic(c["head"]))
            if head in bank.bank:
                raise ValueError("Held headword in training index")
            for q in c["examples"]:
                usage = lex.src.read_strip(pic(q["png"]))
                found = list(bank.matches(head, usage))
                row = {
                    "head": c["id"],
                    "id": q["id"],
                    "head_png": c["head"],
                    "usage_png": q["png"],
                    "arms": {},
                }
                for arm in summaries:
                    hits = [
                        (
                            i,
                            j,
                            o,
                            k,
                            [
                                r["loc"]
                                for s, r in defs
                                if arm == "expanded" or s == "previous"
                            ],
                        )
                        for i, j, o, k, defs in found
                    ]
                    hits = [h for h in hits if h[4]]
                    row["arms"][arm] = hits
                    flags = dict(
                        inputs=1,
                        has_any=bool(hits),
                        full_usage=any(i == 0 and j == len(usage) for i, j, *_ in hits),
                        overlapping_extension=any(
                            o and j - i > 1 for i, j, o, k, refs in hits
                        ),
                        containing_extension=any(k for i, j, o, k, refs in hits),
                        spans=len(hits),
                    )
                    summaries[arm].update(flags)
                flags = [
                    any(o and j - i > 1 for i, j, o, k, refs in row["arms"][arm])
                    for arm in summaries
                ]
                if flags == [False, True] and first_added is None:
                    first_added = q["id"]
                if not flags[1] and first_miss is None:
                    first_miss = q["id"]
                examples.append(row)
    if len(cases) != 204 or len(examples) != 408:
        raise ValueError("Incomplete Chinese-only projection")
    result_dir = lex.EVIDENCE / "coverage"
    with TemporaryDirectory(dir=lex.EVIDENCE) as tmp:
        d = Path(tmp) / "coverage"
        d.mkdir()
        write_gzip(d / "spans.jsonl.gz", (line(x) for x in examples))
        report = dict(
            source_addresses_replayed=n,
            held_heads_in_bank=0,
            total_heads=len(cases),
            summaries=summaries,
            first_new_overlapping_extension=first_added,
            first_without_overlapping_extension=first_miss,
            spans_sha256=lex.hashfile(d / "spans.jsonl.gz"),
            preparation_sha256=lex.hashfile(lex.PREP),
        )
        (d / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        d.rename(result_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    check()
