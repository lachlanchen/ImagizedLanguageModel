"""Replay the one registered Kaikki entry. Keep publisher text in the private cache."""

import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

from scripts.etym.affix_definition_data import ROOT, check, digest, read, sha
from scripts.etym.build_en import MORPH, morph_of
from scripts.etym.prepare_affix_definitions import write

PUBLIC = ROOT / "references/evidence/derivative_novel_gloss"
CACHE = ROOT / "artifacts/derivative_novel_gloss"
PINS = {
    "html": "d6be2b1b5dcb6c353d193a37221642e4aa18c4e2ea90a2ce20755fd2f33132ce",
    "jsonl": "ebdf516ade41e056152b566f4729c4ebbbc4d9f38530bc0e6684e8e29399f66a",
}


def get(head, ext):
    path = CACHE / f"{head}.{ext}"
    url = f"https://kaikki.org/dictionary/English/meaning/{head[0]}/{head[:2]}/{head}.{ext}"
    if not path.exists():
        request = Request(
            url, headers={"User-Agent": "ILM dictionary source verification/1.0"}
        )
        with urlopen(request, timeout=20) as r:
            raw = r.read(1_000_001)
        check(
            len(raw) <= 1_000_000 and digest(raw) == PINS[ext],
            "Publisher record has changed",
        )
        write(path, raw)
    check(sha(path) == PINS[ext], "Private publisher bytes changed")
    return url, path.read_bytes()


def run():
    os.umask(0o077)
    check(len(os.sched_getaffinity(0)) == 1, "Use a single CPU")
    local = PUBLIC / "local.json"
    row = read(
        local, "ee9fe7fc7196e148006cf9f58f3d367feb0bc5904ff597961abea7b2fc0fca6b"
    )["selected_original_entry"]
    head = row["head"]
    page_url, html = get(head, "html")
    data_url, raw = get(head, "jsonl")
    page = BeautifulSoup(html, "html.parser")
    check(
        any(a.get("href") == head + ".jsonl" for a in page.select("a[href]")),
        "Unlinked entry bytes",
    )
    dates = re.search(
        r"extracted on (\d{4}-\d{2}-\d{2}) from the enwiktionary dump dated (\d{4}-\d{2}-\d{2})",
        page.get_text(" ", strip=True),
    )
    check(dates, "Publisher dates unavailable")
    original = [json.loads(line) for line in raw.splitlines()]
    check(len(original) == 1, "Ambiguous source entry")
    entry = original[0]
    check(
        entry["lang_code"] == "en" and entry["word"] == head and entry["pos"] == "adv",
        "Wrong word/language/POS",
    )
    (local_entry,) = row["word_rows"]
    check(
        entry["pos"] in local_entry["pos"]
        and (entry.get("etymology_number") or 1) == local_entry["etymology_number"],
        "Different original etymology or POS",
    )
    templates = entry["etymology_templates"]
    check(len(templates) == 1 and templates[0]["name"] in MORPH, "Ambiguous formation")
    _, pair = morph_of(templates[0])
    check(
        [(p["kind"], p["form"]) for p in pair]
        == [("base", row["base"]), ("suffix", row["affix"])],
        "Formation mismatch",
    )
    sense_addresses = []
    for si, s in enumerate(entry["senses"]):
        for gi, g in enumerate(s.get("glosses", [])):
            check(
                isinstance(g, str)
                and g.strip()
                and g not in (entry.get("etymology_text"), templates[0]["expansion"]),
                "Invalid head-sense field",
            )
            sense_addresses.append(
                dict(
                    json_pointer=f"/senses/{si}/glosses/{gi}",
                    utf8_sha256=digest(g.encode()),
                )
            )
    check(len(sense_addresses) == 1, "Changed selected witness")
    result = dict(
        local_receipt_sha256=sha(local),
        selected_source=row,
        publisher_page=page_url,
        publisher_jsonl=data_url,
        publisher_sha256=PINS,
        publisher_extraction_date=dates[1],
        publisher_wiktionary_dump_date=dates[2],
        entry_line_one_based=1,
        language=entry["lang_code"],
        pos=entry["pos"],
        original_etymology_number=entry.get("etymology_number"),
        compact_extractor_default_etymology_number=1,
        formation_pointer="/etymology_templates/0",
        senses=sense_addresses,
        verified_publisher_heads=1,
        verified_publisher_senses=1,
        whole_dump_byte_identity_verified=False,
        licence="English Wiktionary contributors via Kaikki/Wiktextract, CC BY-SA 4.0 and GFDL",
        verifier_sha256=sha(Path(__file__)),
    )
    write(
        PUBLIC / "witness.json",
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(sha(PUBLIC / "witness.json"))


if __name__ == "__main__":
    run()
