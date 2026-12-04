"""Seal the exact image request bodies for the 45 distinct Huadong carriers."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from scripts import reserve_hyz_topic_qwen as panel

SELECTION = "c52673c5d3b137c6cc52f548ab7f21cba9abe81bb06b3688399dfe3b2aeaa5c9"


def main():
    selection = panel.PUBLIC / "reservation.json"
    panel.previous.service.bound(selection, SELECTION)
    plan, bodies = panel.prepare()
    panel.wire.require(
        panel.wire.compact(plan) == selection.read_bytes(), "Changed reservation"
    )
    buffer = BytesIO()
    members = {}
    with ZipFile(buffer, "w") as bank:
        for i, (row, body) in enumerate(zip(plan["cases"], bodies, strict=True), 1):
            name = f"{i:03d}.request.json"
            bank.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
            members[name] = row["request_sha256"]
    output = panel.PUBLIC / "requests.zip"
    panel.wire.immutable(output, buffer.getvalue())
    receipt = panel.PUBLIC / "requests.json"
    panel.wire.immutable(
        receipt,
        panel.wire.compact(
            dict(
                reservation_sha256=SELECTION,
                requests_sha256=panel.wire.file_hash(output),
                script_sha256=panel.wire.file_hash(Path(__file__)),
                members=members,
                n=len(bodies),
            )
        ),
    )
    print(panel.wire.file_hash(receipt), panel.wire.file_hash(output))


if __name__ == "__main__":
    main()
