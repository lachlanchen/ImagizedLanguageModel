"""Reserve translation review sources without importing the English-reference reader."""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PARTITION = ROOT / "references/evidence/visual_translation_partition"
OUT = ROOT / "references/evidence/visual_sentence_translation_assessment"
PROTOCOL = ROOT / "references/visual_sentence_translation_assessment_protocol.md"
PROTOCOL_SHA = "50ad26dd20cc23df4ed8adcbcd8d478662e311bc90a733a9decd13d47b5c9fe6"
PREFIX = "visual-translation-meaning-v1"
DOMAINS = ("tatoeba", "kaikki")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def checked(path, key):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == key, f"Digest mismatch for {path}")
    return content


def ordering(r):
    return (sha256("|".join((PREFIX, r["domain"], r["component"], r["id"])).encode()).digest(), r["id"])


def select(rows):
    require(
        Counter(r["domain"] for r in rows) == {d: 128 for d in DOMAINS},
        "Expected 128 sources per domain",
    )
    for field in ("component", "id", "zh_ink", "png_sha256", "member"):
        require(len({r[field] for r in rows}) == len(rows), f"Repeated {field}")
    require([r["domain"] for r in rows] == [d for d in DOMAINS for _ in range(128)], "Source order")
    return [
        r for d in DOMAINS for r in sorted((r for r in rows if r["domain"] == d), key=ordering)[:16]
    ]


def reserve(partition_sha):
    checked(PROTOCOL, PROTOCOL_SHA)
    files = json.loads(checked(PARTITION / "partition.json", partition_sha))["files"]
    roster_sha, archive_sha = files["sources.jsonl"], files["sources.zip"]
    rows = list(map(json.loads, checked(PARTITION / "sources.jsonl", roster_sha).splitlines()))
    expected_fields = {"id", "component", "zh_ink", "domain", "member", "png_sha256"}
    require(all(r.keys() == expected_fields for r in rows), "Unexpected source metadata")
    panel = select(rows)
    with ZipFile(io.BytesIO(checked(PARTITION / "sources.zip", archive_sha))) as z:
        require(
            set(z.namelist()) == {r["member"] for r in rows} and len(z.infolist()) == len(rows),
            "Archive roster differs",
        )
        for r in rows:
            require(r["member"] == r["id"] + ".png", "Unexpected PNG member address")
            blob = z.read(r["member"])
            require(sha256(blob).hexdigest() == r["png_sha256"], "Source PNG address mismatch")
            with Image.open(io.BytesIO(blob)) as im:
                require(
                    im.mode == "L"
                    and im.format == "PNG"
                    and im.height == 32
                    and im.width % 32 == 0
                    and im.width > 0,
                    "Malformed source strip",
                )
                im.load()
    receipt = {
        "protocol_sha256": PROTOCOL_SHA,
        "partition_sha256": partition_sha,
        "source_roster_sha256": roster_sha,
        "source_archive_sha256": archive_sha,
        "prefix": PREFIX,
        "population": len(rows),
        "panel": panel,
        "reviewers": {"primary": "Mill, model reviewer", "secondary": "separate model reviewer"},
    }
    raw = (json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reservation.json"
    if path.exists():
        require(path.read_bytes() == raw, "Existing panel differs")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    return sha256(raw).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-sha256", required=True)
    print(reserve(parser.parse_args().partition_sha256))
