"""Verify the independent releases before joining and scoring Xu opening clauses."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from scripts.etym import shuowen_seal_gloss_data as d
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss

OUT = d.ROOT / "references/evidence/shuowen_seal_gloss_assessment"
QWEN = d.ROOT / "references/evidence/seal_gloss_qwen"
ATLAS = d.ROOT / "datasets/ilm_etym/glyphs/evobc_seal.parquet"
CHECK = d.require
SPLITS = ("dev", "test")


def save(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def authenticate(pin):
    needed = {
        s + "." + suffix
        for s in SPLITS
        for suffix in ("emissions.jsonl.gz", "pixels.zip")
    }
    release = d.verify_release(
        d.NATIVE / "freeze.json", pin, needed, [d.RECEIPT, d.MODEL]
    )
    with gzip.open(d.MODEL.parent / "dictionary.json.gz", "rt") as f:
        gallery = json.load(f)
    exemplars = {r["ref"]: r for r in gallery["rows"]}
    atlas = {}
    for batch in pq.ParquetFile(ATLAS).iter_batches(columns=["glyph_id", "bits"]):
        atlas.update((r["glyph_id"], r["bits"]) for r in batch.to_pylist())
    counts = {}
    with d.crop_archive() as jpeg:
        for s in SPLITS:
            rows = d.read_jsonl(d.NATIVE / f"{s}.emissions.jsonl.gz")
            with ZipFile(d.NATIVE / f"{s}.pixels.zip") as z:
                names = z.namelist()
                CHECK(len(names) == len(set(names)), "Duplicate member")
                used = set()
                checked = {}
                for emitted, src in zip(rows, d.inputs(s), strict=True):
                    CHECK(
                        all(emitted[k] == src[k] for k in ("id", "source", "group"))
                        and set(emitted["arms"]) == d.ARMS,
                        "Source or arm order",
                    )
                    member = src["source"] + ".jpg"
                    raw = z.read(member)
                    CHECK(
                        sha256(raw).hexdigest() == src["source"]
                        and raw == jpeg(src["id"]),
                        "Query image",
                    )
                    used.add(member)
                    for arm, obj in emitted["arms"].items():
                        ref = obj["ref"]
                        if ref is None:
                            CHECK(
                                obj["ref_image"] is None
                                and (arm == "frequency" or obj["head"] is None),
                                "Unexpected missing witness",
                            )
                            continue
                        r = exemplars[ref]
                        CHECK(
                            r["canonical_sha256"] != src["canonical_sha256"]
                            and obj["visual_head"] == r["head"]
                            and (not arm.startswith("closed") or r["closed"]),
                            "Ineligible exemplar",
                        )
                        member = obj["ref_image"] + (".png" if ref in atlas else ".jpg")
                        used.add(member)
                        if ref in checked:
                            CHECK(checked[ref] == member, "Inconsistent witness image")
                            continue
                        raw = z.read(member)
                        CHECK(
                            sha256(raw).hexdigest() == obj["ref_image"], "Witness hash"
                        )
                        if ref in atlas:
                            with Image.open(BytesIO(raw)) as im:
                                CHECK(
                                    im.size == (64, 64)
                                    and im.mode == "L"
                                    and np.array_equal(
                                        np.asarray(im).ravel(),
                                        255
                                        * (
                                            1
                                            - np.unpackbits(
                                                np.frombuffer(
                                                    atlas[ref], dtype=np.uint8
                                                )
                                            )
                                        ),
                                    ),
                                    "Physical atlas mismatch",
                                )
                        else:
                            CHECK(raw == jpeg(ref), "Wrong crop witness")
                        checked[ref] = member
                CHECK(used == set(names), "Unaddressed archive member")
                counts[s] = dict(
                    cases=len(rows),
                    arm_instances=len(rows) * len(d.ARMS),
                    members=len(names),
                    distinct_witnesses=len(checked),
                )
    return dict(
        freeze_sha256=pin,
        preparation_sha256=d.hash_file(d.RECEIPT),
        bindings=len(release["bindings"]),
        splits=counts,
    )


def check_comparator(pin):
    files = {"plan.json", "responses.json", "raw.zip", "cost.json"}
    d.verify_release(
        QWEN / "freeze.json",
        pin,
        files,
        [d.RECEIPT, d.MODEL, QWEN / "reservation.json", d.NATIVE / "freeze.json"],
    )
    expected = json.loads((QWEN / "reservation.json").read_bytes())["cases"]
    answers = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    with ZipFile(QWEN / "raw.zip") as bank:
        for src, ans in zip(expected, answers, strict=True):
            CHECK(
                all(src[k] == ans[k] for k in ("id", "split", "source", "group")),
                "Wrong supplemental cohort",
            )
            CHECK(
                sha256(bank.read(ans["request_member"])).hexdigest()
                == src["request_sha256"],
                "Wrong request",
            )
            CHECK(bank.read(ans["utf8_member"]) == ans["text"].encode(), "Wrong UTF8")
    CHECK(len(expected) == 48, "Expected both panels")


def interval(values):
    data = np.array(values, dtype=np.float64)
    rng = np.random.default_rng(20261204)
    draws = np.concatenate(
        [
            data[rng.integers(0, len(data), size=(100, len(data)))].mean(1)
            for _ in range(100)
        ]
    )
    return np.quantile(draws, [0.025, 0.975]).tolist()


def score(native_sha, qwen_sha):
    integrity = authenticate(native_sha)
    check_comparator(qwen_sha)

    xu = {r["id"]: r for r in d.codh.xu_entries()}
    fit_gloss = {r["gloss"] for r in d.train()}
    gallery = json.load(gzip.open(d.MODEL.parent / "dictionary.json.gz"))
    exposure = {scope: defaultdict(list) for scope in ("open", "closed")}
    all_hashes = Counter()
    for g in gallery["rows"]:
        all_hashes[g["canonical_sha256"]] += 1
        head = g["head"]
        clause = gallery["entries"][head]["gloss"]
        for scope, rows in exposure.items():
            if scope == "open" or g["closed"]:
                for key in (("head", head), ("gloss", clause)):
                    rows[key].append(g["canonical_sha256"])
    out = []
    results = {}
    for split in SPLITS:
        refs = d.references(
            split,
            freeze_path=d.NATIVE / "freeze.json",
            freeze_sha256=native_sha,
            supplemental_path=QWEN / "freeze.json",
            supplemental_sha256=qwen_sha,
        )
        rows = d.read_jsonl(d.NATIVE / f"{split}.emissions.jsonl.gz")
        scores = defaultdict(Counter)
        transitions = Counter()
        families = defaultdict(list)
        coverage = Counter()
        specimens = {}
        with ZipFile(d.NATIVE / f"{split}.pixels.zip") as z:
            for gold, src, ans in zip(refs, d.inputs(split), rows, strict=True):
                CHECK(gold["id"] == src["id"] == ans["id"], "Label order")
                x = xu[gold["xu_id"]]
                CHECK(
                    gold["head"] == x["char"]
                    and gold["text"] == x["text"]
                    and gold["gloss"] == compact_gloss(x["text"]),
                    "Gold source",
                )
                row = {k: gold[k] for k in ("id", "head", "xu_id", "gloss")}
                row.update(
                    split=split,
                    group=src["group"],
                    source=src["source"],
                    arms={},
                    coverage={},
                )
                signature = src["canonical_sha256"]
                CHECK(
                    ans["excluded"] == all_hashes[signature],
                    "Different identical-ink exclusion count",
                )
                row["excluded"] = all_hashes[signature]
                coverage["excluded_images"] += row["excluded"]
                coverage["queries_with_exclusion"] += row["excluded"] > 0
                row["fit_gloss"] = gold["gloss"] in fit_gloss
                coverage["fit_gloss"] += row["fit_gloss"]
                for scope, inv in exposure.items():
                    for key in ("head", "gloss"):
                        v = any(h != signature for h in inv[key, gold[key]])
                        row["coverage"][scope + "_" + key] = v
                        coverage[scope + "_" + key] += v
                for name, obj in ans["arms"].items():
                    if obj["head"] is not None:
                        selected = xu[obj["xu_id"]]
                        CHECK(
                            selected["char"] == obj["head"]
                            and obj["gloss"] == compact_gloss(selected["text"])
                            and selected["text"] == obj["text"],
                            "Selected original entry does not match answer",
                        )
                    h, g = obj["head"] == gold["head"], obj["gloss"] == gold["gloss"]
                    rec = dict(
                        head=h, gloss=g, both=h and g, different_head_gloss=g and not h
                    )
                    scores[name].update(rec)
                    row["arms"][name] = rec
                a = row["arms"]["open_learned"]["gloss"]
                b = row["arms"]["open_optical"]["gloss"]
                tag = {
                    (True, False): "gain",
                    (False, True): "loss",
                    (True, True): "both",
                    (False, False): "neither",
                }[a, b]
                transitions[tag] += 1
                families[src["group"]].append(int(a) - int(b))
                if tag in {"gain", "loss"} and tag not in specimens:
                    dest = OUT / "specimens" / split / tag
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / "source.jpg").write_bytes(z.read(src["source"] + ".jpg"))
                    specimen = dict(gold=gold, original_source=src, comparisons={})
                    for arm in ("open_learned", "open_optical"):
                        info = ans["arms"][arm]
                        specimen["comparisons"][arm] = info
                        if info["ref_image"]:
                            ext = "jpg" if info["ref"].endswith(".jpg") else "png"
                            (dest / f"{arm}.{ext}").write_bytes(
                                z.read(info["ref_image"] + "." + ext)
                            )
                    (dest / "entries.json").write_text(
                        json.dumps(specimen, ensure_ascii=False, indent=2) + "\n"
                    )
                    specimens[tag] = str(dest.relative_to(d.ROOT))
                out.append(row)
        diffs = [sum(v) / len(v) for v in families.values()]
        ci = interval(diffs)
        results[split] = dict(
            n=len(rows),
            families=len(diffs),
            counts=dict(scores),
            coverage=coverage,
            transitions={
                k: transitions[k] for k in ("both", "gain", "loss", "neither")
            },
            family_mean=float(np.mean(diffs)),
            interval=ci,
            positive_lower=ci[0] > 0,
            specimens=specimens,
        )
    d.write_jsonl(OUT / "scores.jsonl.gz", out)
    save(
        "result.json",
        dict(
            native_sha256=native_sha,
            qwen_sha256=qwen_sha,
            authentication=integrity,
            ledgers_sha256=d.hash_file(OUT / "scores.jsonl.gz"),
            splits=results,
            passed=all(s["positive_lower"] for s in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha", required=True)
    parser.add_argument("--qwen-sha")
    args = parser.parse_args()
    if args.qwen_sha:
        score(args.native_sha, args.qwen_sha)
    else:
        save("native_authentication.json", authenticate(args.native_sha))
