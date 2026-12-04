"""Fetch each sealed word's two publisher addresses at most once, preserving failures."""

from datetime import datetime, timezone
import fcntl
import json
import os
import time

import requests
from urllib3.exceptions import HTTPError as TransportError

from scripts.etym import masked_count_definition_data as src
from scripts.etym.affix_definition_data import check, digest, sha
from scripts.etym.prepare_affix_definitions import write
from scripts.etym.fetch_unlisted_head_entries import MAX_BYTES

CACHE = src.PRIVATE / "publisher"


def fetch(session, folder, row, kind):
    head = row["head"]
    url = f"https://kaikki.org/dictionary/English/meaning/{head[0]}/{head[:2]}/{head}.{kind}"
    intent = folder / (kind + ".intent")
    receipt = folder / (kind + ".json")
    address = dict(url=url, source_sha256=src.SOURCES_SHA256, id=row["id"])
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        check(
            all(meta[k] == v for k, v in address.items()),
            "Cached request address changed",
        )
        if meta.get("body"):
            check(
                sha(folder / meta["body"]) == meta["body_sha256"],
                "Cached original changed",
            )
        return
    meta = address.copy()
    if intent.exists():
        check(json.loads(intent.read_bytes()) == address, "Wrong pending request")
        meta["error"] = "prior_request_interrupted"
    else:
        write(intent, json.dumps(address).encode())
        meta["at_utc"] = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()
        try:
            with session.get(
                url, timeout=(8, 14), stream=True, allow_redirects=False
            ) as response:
                body = response.raw.read(MAX_BYTES + 1, decode_content=True)
                meta.update(
                    body_sha256=digest(body),
                    body=kind + ".body",
                    oversize=len(body) > MAX_BYTES,
                    status=response.status_code,
                    content_type=response.headers.get("Content-Type"),
                )
                write(folder / meta["body"], body)
        except (requests.RequestException, TransportError, OSError) as exc:
            meta["error"] = type(exc).__name__
        meta["seconds"] = time.monotonic() - start
    write(receipt, (json.dumps(meta, indent=2) + "\n").encode())


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    os.umask(0o077)
    CACHE.mkdir(parents=True, exist_ok=True)
    cases = src.manifest()["cases"]
    check(len(cases) == len({x["head"] for x in cases}) == 48, "Wrong source roster")
    with (CACHE / "owner.lock").open("a") as lock, requests.Session() as session:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session.headers.update(
            {
                "User-Agent": "ImagizedLanguageModel licensed dictionary research/1.0",
                "Accept-Encoding": "identity",
            }
        )
        for i, r in enumerate(cases):
            folder = CACHE / r["id"]
            folder.mkdir(exist_ok=True)
            for ext in ("jsonl", "html"):
                fetch(session, folder, r, ext)
            if (i + 1) % 12 == 0:
                print("Publisher records checked:", i + 1, flush=True)


if __name__ == "__main__":
    run()
