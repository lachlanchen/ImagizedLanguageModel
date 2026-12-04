"""Replay the addressed sense review against the saved single-word HTTP responses."""

from collections import Counter
import json
import os
from pathlib import Path
import re

from bs4 import BeautifulSoup

from ilm import derivative_ink as ink
from scripts.etym import masked_count_definition_data as src
from scripts.etym.affix_definition_data import check, digest, read, sha
from scripts.etym.fetch_masked_count_definitions import CACHE
from scripts.etym.prepare_affix_definitions import jsonl, usable, write
from scripts.etym.verify_unlisted_head_entries import accepted_entry

CHECKS_SHA = "905da6ffd8816d37cc3bb39636a9836ed0cf927588914f9ead855302a5f0252b"
RIGHTS_SHA = "cf9de3055d71ac51596e43a998724fc8ee192177fc7720f7227b02205e4b9e67"


def original(row, kind):
    folder = CACHE / row["id"]
    head = row["head"]
    url = f"https://kaikki.org/dictionary/English/meaning/{head[0]}/{head[:2]}/{head}.{kind}"
    address = dict(id=row["id"], source_sha256=src.SOURCES_SHA256, url=url)
    intent = json.loads((folder / (kind + ".intent")).read_bytes())
    record = json.loads((folder / (kind + ".json")).read_bytes())
    check(
        intent == address and all(record[k] == v for k, v in address.items()),
        "Unbound publisher address",
    )
    public = {
        k: record.get(k) for k in ("url", "status", "body_sha256", "error", "oversize")
    }
    if "body" not in record:
        return None, public
    check(record["body"] == kind + ".body", "Unexpected original member")
    raw = (folder / record["body"]).read_bytes()
    check(digest(raw) == record["body_sha256"], "Original response changed")
    return (raw if record["status"] == 200 and not record["oversize"] else None), public


def inspect(row, review):
    raw, response = original(row, "jsonl")
    html, page_response = original(row, "html")
    public = {k: row[k] for k in ("id", "group", "split", "ordinal", "rank")}
    public.update(jsonl=response, html=page_response)
    reasons = Counter()
    definitions = {}
    inspected = []
    locations = {(v["line"], v["sense"], v["gloss"]): v for v in review["checks"]}
    check(
        len(locations) == len(review["checks"]) and review["id"] == row["id"],
        "Wrong review row",
    )
    if raw is not None and html is not None:
        check(digest(raw) == review["body_sha256"], "Different reviewed JSONL")
        page = BeautifulSoup(html, "html.parser")
        links = {a.get("href") for a in page.select("a[href]")}
        dates = re.search(
            r"extracted on (\d{4}-\d{2}-\d{2}) from the enwiktionary dump dated (\d{4}-\d{2}-\d{2})",
            page.get_text(" ", strip=True),
        )
        article = "https://en.wiktionary.org/wiki/" + row["head"] + "#English"
        if dates and row["head"] + ".jsonl" in links and article in links:
            public.update(extraction_date=dates[1], dump_date=dates[2], article=article)
            for line, encoded in enumerate(raw.splitlines(), 1):
                entry = json.loads(encoded)
                formation = accepted_entry(row, entry)
                if formation is None:
                    reasons["formation_or_pos_mismatch"] += 1
                    continue
                for si, s in enumerate(entry.get("senses", [])):
                    glosses = [
                        (i, g)
                        for i, g in enumerate(s.get("glosses", []))
                        if isinstance(g, str) and g.strip()
                    ]
                    if not glosses:
                        reasons["no_gloss"] += 1
                        continue
                    gi, g = glosses[-1]
                    v = locations.pop((line, si, gi))
                    check(digest(g.encode()) == v["sha256"], "Detached sense decision")
                    addr = dict(
                        line=line,
                        **formation,
                        sense=si,
                        gloss=gi,
                        utf8_sha256=v["sha256"],
                        jsonl_sha256=response["body_sha256"],
                        url=response["url"],
                    )
                    outcome = v["decision"]
                    if not usable(g):
                        check(outcome == "unrenderable", "Unexpected unsupported glyph")
                    if outcome == "standalone":
                        check(
                            ink.read_answer(ink.answer(g)) == g,
                            "Sense did not physically round-trip",
                        )
                        if g == entry.get("etymology_text") or any(
                            g == t.get("expansion")
                            for t in entry.get("etymology_templates", [])
                        ):
                            outcome = "formation_only"
                        else:
                            definitions.setdefault(g, []).append(addr)
                    reasons[outcome] += 1
                    inspected.append(dict(address=addr, wording=g, outcome=outcome))
        else:
            reasons["edition_or_link_unavailable"] += 1
    else:
        reasons["source_unavailable"] += 1
    check(not locations, "Reviewed sense missing from original edition")
    private = {k: public[k] for k in ("id", "group", "rank", "split", "ordinal")}
    private.update(
        available=bool(definitions),
        definitions=list(definitions),
        addresses=list(definitions.values()),
        reviewed=inspected,
    )
    public.update(
        available=bool(definitions),
        distinct_definitions=len(definitions),
        outcomes=dict(reasons),
    )
    return public, private


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one core")
    checks = read(src.PUBLIC / "sense_checks.json", CHECKS_SHA)
    check(checks["sources_sha256"] == src.SOURCES_SHA256, "Wrong source cohort")
    check(
        sha(src.PRIVATE / "rights/kaikki.html") == RIGHTS_SHA, "Changed licence notice"
    )
    cases, refs = [], []
    for row, review in zip(src.manifest()["cases"], checks["cases"], strict=True):
        case, ref = inspect(row, review)
        cases.append(case)
        refs.append(ref)
    private = src.PRIVATE / "references.jsonl.gz"
    jsonl(private, refs)
    private.chmod(0o600)
    counts = {}
    for s in src.data.SPLITS:
        rows = [r for r in cases if r["split"] == s]
        check(
            len(rows) == len({r["group"] for r in rows}) == 24, "Unexpected split size"
        )
        counts[s] = dict(
            selected=len(rows),
            verified=sum(r["available"] for r in rows),
            verified_definitions=sum(r["distinct_definitions"] for r in rows),
        )
    licence = dict(
        credit="English Wiktionary contributors, extracted by Wiktextract and distributed by Kaikki.org. Tatu Ylonen, Wiktextract: Wiktionary as Machine-Readable Structured Data (LREC 2022).",
        entry_links="cases[].article",
        kaikki="https://kaikki.org/dictionary/",
        kaikki_notice_sha256=RIGHTS_SHA,
        wiktionary_notice="https://en.wiktionary.org/w/index.php?title=Wiktionary:Copyrights&oldid=87545419",
        licences=["CC BY-SA 4.0", "GNU FDL 1.1 or later"],
        cc="https://creativecommons.org/licenses/by-sa/4.0/",
        base_clues="Princeton WordNet 3.0. Original notice in references/evidence/affix_definition_data/WORDNET-LICENSE.txt.",
    )
    result = dict(
        sources_sha256=src.SOURCES_SHA256,
        sense_checks_sha256=CHECKS_SHA,
        private_references_sha256=sha(private),
        counts=counts,
        qualified=all(record["verified"] >= 16 for record in counts.values()),
        cases=cases,
        licence=licence,
        code={
            f: sha(Path(__file__).with_name(f))
            for f in (
                "fetch_masked_count_definitions.py",
                "qualify_masked_count_definitions.py",
                "verify_unlisted_head_entries.py",
            )
        },
    )
    output = src.PUBLIC / "availability.json"
    write(output, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(sha(output), counts, result["qualified"])


if __name__ == "__main__":
    run()
