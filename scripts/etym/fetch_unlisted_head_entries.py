"""Save immutable per-word Kaikki responses for the 48 sealed source families."""

from datetime import datetime, timezone
import fcntl
import json
import os
import time

import requests

from scripts.etym.affix_definition_data import check, digest, sha
from scripts.etym.prepare_affix_definitions import write
from scripts.etym.unlisted_head_data import ROOT, RESERVATION_SHA256, attestations

CACHE = ROOT / "artifacts/unlisted_head_cohort/publisher"
MAX_BYTES = 1_000_000


def fetch(session, folder, head, ext):
    url = f"https://kaikki.org/dictionary/English/meaning/{head[0]}/{head[:2]}/{head}.{ext}"
    receipt = folder / (ext + ".json")
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        check(
            saved["url"] == url and saved["reservation_sha256"] == RESERVATION_SHA256,
            "Unexpected cached request",
        )
        for trial in saved["attempts"]:
            if "body" in trial:
                check(
                    sha(folder / trial["body"]) == trial["body_sha256"],
                    "Changed response body",
                )
        return saved
    trials = []
    for i in range(2):
        item = dict(at=datetime.now(timezone.utc).isoformat())
        start = time.monotonic()
        try:
            with session.get(
                url, timeout=(8, 14), stream=True, allow_redirects=False
            ) as response:
                item["http_status"] = response.status_code
                item["content_type"] = response.headers.get("content-type")
                body = response.raw.read(MAX_BYTES + 1, decode_content=True)
                item["oversize"] = len(body) > MAX_BYTES
                item["body"] = f"{ext}.{i}.body"
                item["body_sha256"] = digest(body)
                write(folder / item["body"], body)
                retry = response.status_code in (408, 429, 500, 502, 503, 504)
        except (requests.RequestException, OSError) as exc:
            item["error"] = type(exc).__name__
            retry = True
        item["seconds"] = time.monotonic() - start
        trials.append(item)
        if not retry or i == 1:
            break
        time.sleep(1)
    saved = dict(url=url, reservation_sha256=RESERVATION_SHA256, attempts=trials)
    write(receipt, (json.dumps(saved, indent=2, sort_keys=True) + "\n").encode())
    return saved


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    os.umask(0o077)
    CACHE.mkdir(parents=True, exist_ok=True)
    cases = sorted(
        (r for s in ("dev", "test") for r in attestations(s)), key=lambda r: r["rank"]
    )
    check(
        len(cases) == 48 and len({r["head"] for r in cases}) == 48, "Unexpected cohort"
    )
    with (CACHE / "fetch.lock").open("a") as lock, requests.Session() as session:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session.headers.update(
            {
                "User-Agent": "ImagizedLanguageModel registered dictionary source audit/1.0",
                "Accept-Encoding": "identity",
            }
        )
        for case in cases:
            folder = CACHE / case["id"]
            folder.mkdir(exist_ok=True)
            for ext in ("jsonl", "html"):
                fetch(session, folder, case["head"], ext)
    print("Completed all 48 selected publisher addresses")


if __name__ == "__main__":
    run()
