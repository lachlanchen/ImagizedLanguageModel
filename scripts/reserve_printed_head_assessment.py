"""Verify the source-only book-crop census and enroll observations before scoring."""

import argparse
from collections import Counter
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.assess_visual_usage import encode, require, save
from scripts.etym import affix_definition_data as derivative
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    compact,
    file_sha,
    read_rows,
    sha,
)

BOOKS = ("jin-root", "jin-affix", "ayto")
EVIDENCE = Path("references/evidence")
OUT = EVIDENCE / "printed_head_assessment"
SRC = EVIDENCE / "printed_derivative_heads"
PROTOCOL = Path("references/printed_head_assessment_protocol.md")
PROTOCOL_SHA = "e7dfa0b8c171f779a236b6c3413c01a5a7b68b869cad1bfc31e12e46a332bc6d"
SHELF = Path("data/etym/private/reference_shelf")
EXPOSURE = EVIDENCE / "derivative_head_exposure/rows.jsonl.gz"
EXPOSURE_SHA = "a0da75771bc3142775722b8438123634dae50b235aec596b808278994e502aba"


def optical_training():
    """Replay the real-label filter and the exact seeded synthetic word selection."""
    with np.load(SHELF / "word_strip_training.npz", allow_pickle=False) as z:
        labels = z["words"]
        splits = z["splits"]
        real = set(labels[splits == "train"])
        fresh = set(labels[splits == "test"])
        surfaces = {sha(a.tobytes()) for a in z["ink"][splits == "train"]}
    with np.load(SHELF / "scan_test.npz", allow_pickle=False) as z:
        tested_jin = set(z["words"])
    with np.load(SHELF / "ayto_scan_test.npz", allow_pickle=False) as z:
        tested_ayto, excluded_ayto = set(z["words"]), set(z["reserved"])
    excluded = fresh | tested_jin | excluded_ayto
    require(not real & excluded, "Optical training and prior holdouts intersect")
    with gzip.open("datasets/ilm_etym/pictured_parts/en.jsonl.gz", "rt") as records:
        candidates = {
            r["word"] for r in map(json.loads, records) if r["split"] == "train"
        }
    choices = sorted(candidates - excluded)
    synthetic = set(
        np.random.default_rng(261202).choice(
            choices, min(len(choices), 10000), replace=False
        )
    )
    flags = dict(
        real_train=real,
        synthetic_train=synthetic,
        jin_fresh=fresh,
        jin_parts=tested_jin,
        ayto_test=tested_ayto,
        ayto_reserved=excluded_ayto,
    )
    return flags, surfaces


def coverage(rows):
    return dict(
        observations=len(rows),
        requests=len({r["id"] for r in rows}),
        crops=len({r["source"] for r in rows}),
        heads=len({r["head"] for r in rows}),
        families=len({r["group"] for r in rows}),
    )


def run(preparation_sha):
    from scripts.etym import printed_derivative_heads as printed
    from ilm.visual_lm.word_strip import normalize_strip
    from scripts.score_derivative_heads import verified

    require(
        file_sha(SRC / "preparation.json") == preparation_sha
        and file_sha(PROTOCOL) == PROTOCOL_SHA
        and file_sha(EXPOSURE) == EXPOSURE_SHA,
        "Wrong source or registration",
    )
    manifest = verified(SRC / "preparation.json", preparation_sha)
    exposure = {r["id"]: r for r in read_rows(EXPOSURE)}
    old, surfaces = optical_training()
    all_rows = []
    summary = {}
    normalized = {}
    sha_for_pair = {}
    group_for_head = {}
    for split in SPLITS:
        rows = []
        reasons = {b: Counter() for b in BOOKS}
        sources = list(printed.inputs(split))
        for ordinal, (r, d) in enumerate(
            zip(sources, derivative.inputs(split), strict=True)
        ):
            sid = d["id"]
            require(
                all(r[k] == d[k] for k in ("id", "head", "group"))
                and r["ordinal"] == ordinal
                and r["split"] == split
                and exposure[sid]["group"] == d["group"],
                "Wrong source order",
            )
            optical = {k: d["head"] in values for k, values in old.items()}
            for label, member in optical.items():
                require(
                    r["exposure"][label] == member, "Wrong optical exposure " + label
                )
            require(
                group_for_head.setdefault(r["head"], r["group"]) == r["group"],
                "Repeated spelling across families",
            )
            first = True
            for book in BOOKS:
                source = r["books"][book]
                reasons[book][source["status"]] += 1
                digest = source["png"]
                require(
                    sha_for_pair.setdefault((book, r["head"]), digest) == digest,
                    "Different first crop on repeated spelling",
                )
                if digest is None:
                    continue
                if digest not in normalized:
                    raw = printed.png(digest)
                    require(sha(raw) == digest, "Private original image changed")
                    with Image.open(BytesIO(raw)) as image:
                        require(
                            image.format == "PNG"
                            and image.mode == "L"
                            and image.n_frames == 1,
                            "Wrong grayscale crop",
                        )
                        normalized[digest] = sha(
                            normalize_strip(np.asarray(image)).tobytes()
                        )
                require(
                    normalized[digest] == source["locator"]["normalized_sha256"]
                    and (normalized[digest] in surfaces)
                    == source["image_exposure"]["real_train"],
                    "Normalized crop or FIT image address disagrees",
                )
                seen = bool(optical["real_train"] or optical["synthetic_train"])
                rows.append(
                    dict(
                        id=sid,
                        ordinal=ordinal,
                        split=split,
                        group=r["group"],
                        head=r["head"],
                        book=book,
                        source=digest,
                        location={k: v for k, v in source.items() if k != "png"},
                        normalized_sha256=normalized[digest],
                        normalized_real_fit=normalized[digest] in surfaces,
                        seen=seen,
                        optical=optical,
                        graph_clean=exposure[sid]["clean"],
                        priority=first,
                    )
                )
                first = False
        selected = [r for r in rows if r["priority"]]
        unseen = [r for r in selected if not r["seen"]]
        novel = coverage(unseen)
        summary[split] = dict(
            original_requests=len(sources),
            original_families=len({r["group"] for r in sources}),
            all_observations=coverage(rows),
            priority=coverage(selected),
            priority_optically_unseen=novel,
            priority_optically_seen=coverage([r for r in selected if r["seen"]]),
            unseen_clean=coverage([r for r in unseen if r["graph_clean"]]),
            books={b: coverage([r for r in rows if r["book"] == b]) for b in BOOKS},
            source_status=reasons,
            feasible=novel["heads"] >= 12 and novel["families"] >= 12,
        )
        all_rows.extend(rows)
    require(
        len(normalized) == manifest["png_members"],
        "Unexpected private native member count",
    )
    path = OUT / "observations.jsonl.gz"
    save(path, gzip.compress(b"".join(compact(r) + b"\n" for r in all_rows), mtime=0))
    result = dict(
        preparation_sha256=preparation_sha,
        protocol_sha256=PROTOCOL_SHA,
        exposure_sha256=EXPOSURE_SHA,
        source_hashes={s: file_sha(SRC / (s + ".sources.jsonl.gz")) for s in SPLITS},
        rows_sha256=file_sha(path),
        splits=summary,
        feasible=all(v["feasible"] for v in summary.values()),
        unique_originals=len(normalized),
        exposure_inventory={k: len(v) for k, v in old.items()},
        script_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "reservation.json", encode(result))
    print(file_sha(OUT / "reservation.json"), json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preparation_sha256")
    run(ap.parse_args().preparation_sha256)
