"""Reserve a source-only panel and mask the six complete frozen answers per case."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import secrets
from zipfile import ZipFile, ZipInfo

from scripts.etym import prepare_duan_commentary as data
from scripts.run_duan_glyph_writer import held_prefixes
from scripts.score_duan_commentary import png_bytes
from ilm.visual_lm.duan_page import pack_note

HOME_DIR = data.ROOT / "references/evidence/duan_program_assessment"
PRIVATE = data.ROOT / "artifacts/duan_program_assessment"
RESERVATION = HOME_DIR / "reservation.json"
ARMS = ("learned", "exchanged", "slot_swap", "lemma_only", "global", "prior")


def write(path, contents):
    path.write_text(
        json.dumps(contents, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def select(cases):
    seen = set()
    result = []
    for r in sorted(
        cases,
        key=lambda r: sha256(("duan-program-blind-v1|" + r["id"]).encode()).digest(),
    ):
        if r["headword"] not in seen:
            result.append(r["id"])
            seen.add(r["headword"])
            if len(result) == 24:
                break
    return result


def reserve():
    path = data._bound("dev.sources.jsonl.gz")
    cases = [
        dict(id=f"{e['id']}/clause/{i}", headword=e["char"])
        for e in held_prefixes(path)
        for i in range(len(e["clauses"]))
    ]
    assert len(cases) == 1026
    receipt = dict(
        ids=select(cases),
        clauses=len(cases),
        source_sha256=data.hashfile(path),
        registration_sha256=data.hashfile(
            data.ROOT / "references/duan_spelling_program_protocol.md"
        ),
    )
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    if RESERVATION.exists():
        assert receipt == json.loads(RESERVATION.read_bytes())
    else:
        write(RESERVATION, receipt)
    return receipt["ids"]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    reserve()
