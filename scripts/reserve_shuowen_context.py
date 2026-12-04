"""Reserve independent pair addresses and free-reading families before fitting."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import gzip
from zipfile import ZipFile

from PIL import Image
from scripts.etym import shuowen_codh_source as codh
from scripts.assess_visual_usage import encode, save, require

ROOT = Path("references/evidence")
DATA = ROOT / "shuowen_usage_data"
PREP = DATA / "preparation.json"
OUT = ROOT / "shuowen_context_assessment"
PRIOR = ROOT / "seal_radical_assessment/reservation.json"
PROTOCOL = Path("references/shuowen_context_assessment_protocol.md")
PREP_PIN = "55e4002c9622b7109d8a0ed2d3ba367759e34e8908829f30ced46955a7eaa2a1"
PRIOR_PIN = "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98"


def sha(raw):
    return sha256(raw).hexdigest()


def entries(path):
    with gzip.open(path) as stream:
        return [json.loads(row) for row in stream]


def rank(tag, split, sid):
    return sha(f"xu-usage-{tag}-v1|{split}|{sid}".encode())


def reserve():
    require(
        sha(PREP.read_bytes()) == PREP_PIN and sha(PRIOR.read_bytes()) == PRIOR_PIN,
        "Source or old panel changed",
    )
    prep = json.loads(PREP.read_bytes())
    bindings = {
        str(PREP): PREP_PIN,
        str(PRIOR): PRIOR_PIN,
        str(PROTOCOL): sha(PROTOCOL.read_bytes()),
    }
    for name, pin in prep["files"].items():
        require(sha((DATA / name).read_bytes()) == pin, name)
    old_groups = {r["group"] for r in json.loads(PRIOR.read_bytes())["cases"]}
    rows, pairs, panels, unpaired, counts = {}, {}, {}, {}, {}
    accepted_groups = set()
    with codh.crop_archive() as jpeg, ZipFile(DATA / "contexts.zip") as archive:
        for split, total in (("dev", 40), ("test", 41)):
            ledger = entries(DATA / (split + ".sources.jsonl.gz"))
            groups = {r["group"] for r in ledger}
            require(
                len(groups) == len(ledger) == total and not (groups & accepted_groups),
                "Duplicated family",
            )
            accepted_groups.update(groups)
            rows[split] = []
            for i, r in enumerate(ledger):
                require(
                    r["split"] == split
                    and r["ordinal"] == i
                    and sha(jpeg(r["id"])) == r["source"],
                    "Original crop",
                )
                mask_at = None
                if r["context"] is not None:
                    raw = archive.read(r["context"] + ".png")
                    require(sha(raw) == r["context"], "Quotation bytes")
                    with Image.open(BytesIO(raw)) as image:
                        require(
                            image.mode == "L" and image.size == (32 * r["cells"], 32),
                            "Quotation geometry",
                        )
                        positions = [
                            j
                            for j in range(r["cells"])
                            if image.crop((32 * j, 0, 32 * (j + 1), 32)).tobytes()
                            == bytes([127]) * 1024
                        ]
                    require(len(positions) == 1, "Mask count")
                    mask_at = positions[0]
                donor = ledger[(i + 1) % total]
                require(donor["group"] != r["group"], "Same-family donor")
                rows[split].append(
                    {
                        k: r[k]
                        for k in (
                            "id",
                            "group",
                            "split",
                            "ordinal",
                            "source",
                            "context",
                            "cells",
                            "status",
                        )
                    }
                    | dict(donor_id=donor["id"], mask_at=mask_at)
                )
            ordered = sorted(
                ledger, key=lambda r: (rank("pair", split, r["id"]), r["id"].encode())
            )
            ids = [r["id"] for r in ordered]
            pairs[split] = [ids[i : i + 2] for i in range(0, total - 1, 2)]
            unpaired[split] = ids[-1:] if total % 2 else []
            available = sorted(
                ledger,
                key=lambda r: (
                    r["group"] in old_groups,
                    rank("free", split, r["id"]),
                    r["id"].encode(),
                ),
            )
            panels[split] = [r["id"] for r in available[:16]]
            counts[split] = dict(
                families=total,
                old_overlap=len(groups & old_groups),
                primary_pairs=len(pairs[split]),
                free_families=16,
                panel_old_overlap=sum(r["group"] in old_groups for r in available[:16]),
            )
    result = dict(
        bindings=bindings,
        cases=rows,
        pairs=pairs,
        unpaired=unpaired,
        free_panel=panels,
        counts=counts,
    )
    path = OUT / "reservation.json"
    save(path, encode(result))
    print(sha(path.read_bytes()), bindings[str(PROTOCOL)], counts)


if __name__ == "__main__":
    reserve()
