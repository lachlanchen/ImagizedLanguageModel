"""Seal exact pictured head-only definition requests without opening reference entries."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts import reserve_derivative_qwen as earlier
from scripts.etym import unlisted_head_data as source

wire = earlier.wire
ROOT = source.ROOT
PUBLIC = ROOT / "references/evidence/unlisted_head_qwen"
PROTOCOL = ROOT / "references/unlisted_head_qwen_protocol.md"
HEAD_INSTRUCTION = "The image shows an English word. Give a brief, complete English dictionary definition of the word. Give only the definition."


def head_request(image):
    packet = json.loads(earlier.request(image))
    packet["messages"][0]["content"] = HEAD_INSTRUCTION
    return wire.compact(packet)


def archive(files):
    out = BytesIO()
    with ZipFile(out, "w") as z:
        for name, body in sorted(files.items()):
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return out.getvalue()


def bindings(paths):
    return {str(p.relative_to(ROOT)): wire.file_hash(p) for p in paths}


def main():
    cases, files = [], {}
    for split in ("dev", "test"):
        for ordinal, r in enumerate(source.inputs(split)):
            wire.require(
                r["ordinal"] == ordinal and r["split"] == split,
                "Unexpected source order",
            )
            body = head_request(r["png"])
            key = wire.digest(body)
            member = key + ".request.json"
            wire.require(
                files.setdefault(member, body) == body, "Wire digest collision"
            )
            cases.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    split=split,
                    ordinal=ordinal,
                    rank=r["rank"],
                    head_png=r["source"],
                    request_sha256=key,
                    request_member=member,
                )
            )
    wire.require(
        [r["split"] for r in cases] == ["dev"] * 24 + ["test"] * 24
        and len({r["group"] for r in cases}) == len({r["id"] for r in cases}) == 48,
        "Expected 24 + 24 reserved families",
    )
    blob = archive(files)
    receipt = dict(
        cases=cases,
        requests_sha256=wire.digest(blob),
        model=wire.TAG,
        manifest_sha256=wire.MANIFEST_SHA,
        options=earlier.OPTIONS,
        system=HEAD_INSTRUCTION,
        source_sha256=source.RESERVATION_SHA256,
        physical_requests=len(files),
        bindings=bindings(
            [
                PROTOCOL,
                ROOT / "references/unlisted_head_writing_protocol.md",
                source.RESERVATION,
                source.PUBLIC / "sources.zip",
                Path(earlier.__file__),
                Path(wire.__file__),
                Path(__file__).resolve(),
            ]
        ),
    )
    wire.immutable(PUBLIC / "head_requests.zip", blob)
    wire.immutable(PUBLIC / "head_requests.json", wire.compact(receipt))
    print(
        wire.file_hash(PUBLIC / "head_requests.json"),
        wire.digest(blob),
        len(cases),
        len(files),
    )


if __name__ == "__main__":
    main()
