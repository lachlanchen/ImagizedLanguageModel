"""Bind source-only head and recovered-page requests; plan shared physical responses."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import reserve_unlisted_head_qwen as heads
from scripts.etym import affix_definition_data as data

wire, PUBLIC, ROOT = heads.wire, heads.PUBLIC, heads.ROOT
PAGES = PUBLIC.with_name("unlisted_head_pages")
HEAD_SHA = "af5901ac3a2aa0f30f0c7b0aadd23b16ce7246639dab4c41adb8f8361f2c8e11"


def allocate(cases, page_rows, head_bodies, png):
    """One wire request per distinct body, preserving first appearance in case/arm order."""
    outputs, by_sha, payloads = [], {}, {}
    for head, page in zip(cases, page_rows, strict=True):
        wire.require(
            all(
                head[k] == page[k]
                for k in ("id", "group", "split", "ordinal", "head_png")
            ),
            "Detached recovered page",
        )
        h = head["head_png"]
        hp = png(h)
        hb = head_bodies[head["request_sha256"]]
        wire.require(
            wire.digest(hp) == h
            and hb == heads.head_request(hp)
            and wire.digest(hb) == head["request_sha256"],
            "Original head image or request changed",
        )
        key = page["page_png"]
        wire.require(
            (key is not None) == (page["page_status"] == "ok"),
            "Page status and image disagree",
        )
        pb = hb
        if key is not None:
            pp = png(key)
            wire.require(wire.digest(pp) == key, "Recovered page image changed")
            pb = heads.earlier.request(pp)
        arms = {}
        for name, body in (("head", hb), ("page", pb)):
            sha = wire.digest(body)
            reused = sha in by_sha
            if not reused:
                number = len(by_sha) + 1
                by_sha[sha] = dict(
                    physical_id=number,
                    request_sha256=sha,
                    request_member=f"{number:03d}.request.json",
                    first_case=head["id"],
                    first_arm=name,
                )
                payloads[by_sha[sha]["request_member"]] = body
            pointer = by_sha[sha]
            wire.require(
                payloads[pointer["request_member"]] == body,
                "Distinct requests share a digest",
            )
            arms[name] = dict(
                pointer, reused=reused, head_fallback=name == "page" and key is None
            )
        outputs.append(
            dict(
                id=head["id"],
                group=head["group"],
                split=head["split"],
                ordinal=head["ordinal"],
                head_png=h,
                page_png=key,
                arms=arms,
            )
        )
    return outputs, list(by_sha.values()), payloads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages-sha", required=True)
    args = p.parse_args()
    original = data.read(PUBLIC / "head_requests.json", HEAD_SHA)
    wire.require(
        data.sha(PUBLIC / "head_requests.zip") == original["requests_sha256"],
        "Changed head request archive",
    )
    required = {heads.source.RESERVATION: heads.source.RESERVATION_SHA256}
    data.validate_release(
        PAGES, args.pages_sha, {"pages.jsonl.gz", "pixels.zip"}, required
    )
    with gzip.open(PAGES / "pages.jsonl.gz", "rt") as stream:
        # Project only the head and actually recovered page. The attested-analysis page is ineligible.
        rows = [
            {
                k: r[k]
                for k in (
                    "id",
                    "group",
                    "split",
                    "ordinal",
                    "head_png",
                    "page_png",
                    "page_status",
                )
            }
            for r in map(json.loads, stream)
        ]
    with ZipFile(PUBLIC / "head_requests.zip") as hb, ZipFile(
        PAGES / "pixels.zip"
    ) as images:
        source_bodies = {
            r["request_sha256"]: hb.read(r["request_member"]) for r in original["cases"]
        }
        cases, physical, payloads = allocate(
            original["cases"],
            rows,
            source_bodies,
            lambda key: images.read(key + ".png"),
        )
    wire.require(
        len(cases) == 48 and 48 <= len(physical) <= 96,
        "Unexpected enrollment or wire count",
    )
    requests = heads.archive(payloads)
    paths = [
        PUBLIC / "head_requests.json",
        PUBLIC / "head_requests.zip",
        heads.source.RESERVATION,
        PAGES / "freeze.json",
        Path(__file__).resolve(),
        heads.PROTOCOL,
        Path(heads.earlier.__file__),
    ]
    pins = original["bindings"] | heads.bindings(paths)
    plan = dict(
        cases=cases,
        physical=physical,
        model=original["model"],
        manifest_sha256=original["manifest_sha256"],
        options=original["options"],
        physical_count=len(physical),
        logical_count=2 * len(cases),
        head_instruction=heads.HEAD_INSTRUCTION,
        page_instruction=heads.earlier.SYSTEM,
        pages_sha256=args.pages_sha,
        requests_sha256=wire.digest(requests),
        bindings=pins,
    )
    wire.immutable(PUBLIC / "requests.zip", requests)
    wire.immutable(PUBLIC / "requests.json", wire.compact(plan))
    print(data.sha(PUBLIC / "requests.json"), wire.digest(requests), len(physical))


if __name__ == "__main__":
    main()
