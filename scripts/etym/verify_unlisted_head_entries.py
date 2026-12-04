"""Authenticate the fixed publisher records and preserve private original senses."""

from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re

from bs4 import BeautifulSoup

from ilm import derivative_ink
from scripts.etym import unlisted_head_data as src
from scripts.etym.affix_definition_data import check, digest, read, sha
from scripts.etym.build_en import MORPH, morph_of
from scripts.etym.fetch_unlisted_head_entries import CACHE
from scripts.etym.prepare_affix_definitions import compact, usable, write


def source_body(folder, ext):
    receipt = folder / (ext + ".json")
    records = json.loads(receipt.read_bytes())
    check(
        records["reservation_sha256"] == src.RESERVATION_SHA256, "Detached HTTP request"
    )
    row = records["attempts"][-1]
    meta = dict(
        url=records["url"],
        attempts=len(records["attempts"]),
        status=row.get("http_status"),
        body_sha256=row.get("body_sha256"),
    )
    if "body" not in row:
        return None, meta
    raw = (folder / row["body"]).read_bytes()
    check(digest(raw) == meta["body_sha256"], "Publisher bytes changed")
    return (raw if meta["status"] == 200 and not row["oversize"] else None), meta


def accepted_entry(r, entry):
    if (entry.get("word"), entry.get("lang_code")) != (r["head"], "en"):
        return None
    addresses = [
        x["row"]
        for x in r["word_rows"]
        if x["etymology_number"] == (entry.get("etymology_number") or 1)
        and entry["pos"] in x["pos"]
    ]
    if not addresses:
        return None
    base = ("base", r["base"])
    affix = r["affix"]
    expected = (
        [base, ("suffix", affix)]
        if affix.startswith("-")
        else [("prefix", affix), base]
    )
    templates = []
    for i, t in enumerate(entry.get("etymology_templates", [])):
        m = morph_of(t) if t["name"] in MORPH else None
        if m is None:
            continue
        if [(p["kind"], p["form"]) for p in m[1]] != expected:
            return None
        templates.append(i)
    if templates:
        return dict(
            template_indices=templates,
            original_word_rows=addresses,
            etymology_number=entry.get("etymology_number"),
            pos=entry["pos"],
        )


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    checks_path = src.PUBLIC / "sense_checks.json"
    checks = read(
        checks_path, "2019485878202227b32812faf1a349831fc811d7f947869d6ecf9f58f1507680"
    )
    review = {r["id"]: r for r in checks["cases"]}
    verified = []
    refs = []
    for r in [x for s in ("dev", "test") for x in src.attestations(s)]:
        folder = CACHE / r["id"]
        raw, raw_meta = source_body(folder, "jsonl")
        html, page_meta = source_body(folder, "html")
        meta = {k: r[k] for k in ("id", "group", "split", "rank", "ordinal")}
        meta.update(jsonl=raw_meta, html=page_meta)
        reasons = Counter()
        definitions = {}
        reviewed = []
        if html is not None and raw is not None:
            page = BeautifulSoup(html, "html.parser")
            dates = re.search(
                r"extracted on (\d{4}-\d{2}-\d{2}) from the enwiktionary dump dated (\d{4}-\d{2}-\d{2})",
                page.get_text(" ", strip=True),
            )
            linked = any(
                a.get("href") == r["head"] + ".jsonl" for a in page.select("a[href]")
            )
            if dates and linked:
                meta.update(extraction_date=dates[1], dump_date=dates[2])
                inspection = review[r["id"]]
                check(
                    inspection["body_sha256"] == digest(raw), "Reviewed different entry"
                )
                by_location = {
                    (v["line"], v["sense"], v["gloss"]): v for v in inspection["checks"]
                }
                for line, encoded in enumerate(raw.splitlines(), 1):
                    entry = json.loads(encoded)
                    formation = accepted_entry(r, entry)
                    if formation is None:
                        reasons["formation_or_pos_mismatch"] += 1
                        continue
                    for si, s in enumerate(entry["senses"]):
                        nonempty = [
                            (gi, g)
                            for gi, g in enumerate(s.get("glosses", []))
                            if isinstance(g, str) and g.strip()
                        ]
                        if not nonempty:
                            reasons["no_gloss"] += 1
                            continue
                        gi, g = nonempty[-1]
                        v = by_location.pop((line, si, gi))
                        check(
                            digest(g.encode()) == v["sha256"],
                            "Reviewed different wording",
                        )
                        addr = dict(
                            line=line,
                            **formation,
                            sense=si,
                            gloss=gi,
                            utf8_sha256=v["sha256"],
                        )
                        outcome = v["decision"]
                        if outcome == "standalone":
                            if (
                                not usable(g)
                                or derivative_ink.read_answer(derivative_ink.answer(g))
                                != g
                            ):
                                outcome = "unrenderable"
                            elif g == entry.get("etymology_text") or any(
                                g == t.get("expansion")
                                for t in entry.get("etymology_templates", [])
                            ):
                                outcome = "formation_only"
                            else:
                                definitions.setdefault(g, []).append(addr)
                        reasons[outcome] += 1
                        reviewed.append(dict(address=addr, wording=g, outcome=outcome))
                check(not by_location, "Reviewed sense failed entry alignment")
            else:
                reasons["edition_or_link_unavailable"] += 1
        else:
            reasons["source_unavailable"] += 1
        meta.update(
            available=bool(definitions),
            distinct_definitions=len(definitions),
            outcomes=dict(reasons),
        )
        verified.append(meta)
        refs.append(
            dict(
                id=r["id"],
                group=r["group"],
                split=r["split"],
                ordinal=r["ordinal"],
                available=bool(definitions),
                definitions=list(definitions),
                addresses=list(definitions.values()),
                reviewed=reviewed,
            )
        )
    check(
        len(review) == len(verified) == 48
        and {r["id"] for r in verified} == set(review),
        "Cohort mismatch",
    )
    private = CACHE.parent / "references.jsonl.gz"
    write(private, gzip.compress(b"".join(compact(r) + b"\n" for r in refs), mtime=0))
    counts = {}
    for s in ("dev", "test"):
        cases = [x for x in verified if x["split"] == s]
        counts[s] = dict(
            selected=len(cases),
            verified=sum(x["available"] for x in cases),
            verified_definitions=sum(x["distinct_definitions"] for x in cases),
        )
    result = dict(
        reservation_sha256=src.RESERVATION_SHA256,
        qualified=all(
            v["selected"] == 24 and v["verified"] >= 16 for v in counts.values()
        ),
        counts=counts,
        cases=verified,
        private_references_sha256=sha(private),
        sense_checks_sha256=sha(checks_path),
        verifier_sha256=sha(Path(__file__)),
        fetcher_sha256=sha(Path(__file__).with_name("fetch_unlisted_head_entries.py")),
        credit="English Wiktionary contributors via Kaikki/Wiktextract. CC BY-SA 4.0 and GFDL.",
        scope="One source auditor checked original English head senses and explicit formations. Single-word publisher responses bind the reported dump dates. Whole-dump byte identity with the November acquisition is unverified.",
    )
    path = src.PUBLIC / "availability.json"
    write(path, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(sha(path), counts, result["qualified"])


if __name__ == "__main__":
    run()
