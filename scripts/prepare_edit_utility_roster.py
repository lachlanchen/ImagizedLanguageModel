"""Seal the visual edit-utility calibration and assessment IDs from the source manifest."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "references/evidence/decontext_data/dev.manifest.jsonl.gz"
PROTOCOL = ROOT / "references/visual_edit_utility_protocol.md"
PUBLIC = ROOT / "references/evidence/edit_utility"
ROSTER = PUBLIC / "roster.json"
MANIFEST_HASH = "11b50b50d24c0446edd95f91a4ef442224b25de6ff2b6f10b4f1864bb1d7ecd4"
PROTOCOL_HASH = "e53603a11203eb9ce10d2897fee38eef2a2ef225fd99bce508b159c937473c80"


def select(rows, calibration_count=512, fresh_count=256):
    calibration, fresh = [], []
    old_components, new_components, seen_ids = set(), set(), set()
    exclusions = Counter()
    for i, row in enumerate(rows):
        ident, component = row["id"], row["component"]
        if ident in seen_ids:
            raise ValueError("Duplicate source ID")
        seen_ids.add(ident)
        entry = dict(
            manifest_index=i,
            **{
                k: row[k]
                for k in (
                    "id",
                    "component",
                    "article_sha256",
                    "paragraph_sha256",
                    "sentence_sha256",
                )
            },
        )
        if i < calibration_count:
            calibration.append(entry)
            old_components.add(component)
        elif component in old_components:
            exclusions["calibration_component"] += 1
        elif component in new_components:
            exclusions["repeated_fresh_component"] += 1
        else:
            fresh.append(entry)
            new_components.add(component)
            if len(fresh) == fresh_count:
                break
    if len(calibration) != calibration_count or len(fresh) != fresh_count:
        raise ValueError("Insufficient eligible sources")
    return dict(
        calibration=calibration,
        fresh=fresh,
        calibration_components=len(old_components),
        fresh_components=len(new_components),
        skipped_after_calibration=dict(exclusions),
        fresh_id_sha256=sha256("\n".join(r["id"] for r in fresh).encode()).hexdigest(),
    )


def run():
    if (
        sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_HASH
        or sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_HASH
    ):
        raise ValueError("Registered source population or protocol changed")
    with gzip.open(MANIFEST, "rb") as f:
        result = select(map(json.loads, f))
    result.update(
        manifest_sha256=MANIFEST_HASH,
        protocol_sha256=PROTOCOL_HASH,
        fresh_id_hash_encoding="SHA-256 of UTF-8 IDs joined with LF, no trailing LF.",
    )
    content = (json.dumps(result, indent=2) + "\n").encode()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    if ROSTER.exists():
        if ROSTER.read_bytes() != content:
            raise ValueError("Stored roster disagrees with fixed source selection")
    else:
        with ROSTER.open("xb") as f:
            f.write(content)
    print(
        result["calibration_components"],
        result["fresh_components"],
        result["fresh_id_sha256"],
        result["fresh"][-1]["manifest_index"],
        result["skipped_after_calibration"],
    )


if __name__ == "__main__":
    run()
