"""Recount frozen restoration from original inscription addresses, native crops and ordered labels."""

import argparse
from collections import defaultdict, Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from scripts import assess_visual_usage as audit
from scripts.reserve_obimd_sign_pair import DATA, PUBLIC, ROOT

BASE = ROOT / "references/evidence/obimd_sign_pair"
ARMS = ("learned", "optical_count", "position_frequency", "exchanged")
require = audit.require


def read_lines(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def ink(blob):
    with Image.open(BytesIO(blob)) as im:
        require(
            im.format == "PNG"
            and im.mode == "L"
            and im.height == 64
            and im.width % 64 == 0,
            "Bad strip",
        )
        result = []
        for offset in range(0, im.width, 64):
            tile = im.crop((offset, 0, offset + 64, 64))
            require(
                tile.getcolors() is not None
                and all(v in (0, 255) for _, v in tile.getcolors()),
                "Unexpected grayscale",
            )
            # Pillow mode 1 packs the leftmost pixel into the most significant bit.
            result.append(tile.point(lambda p: 255 - p).convert("1").tobytes())
        return tuple(result)


def recount(freeze_sha):
    freeze = BASE / "freeze.json"
    require(audit.hashfile(freeze) == freeze_sha, "Unexpected release")
    seal = audit.read(freeze)
    for root, names in ((BASE, seal["files"]), (ROOT, seal["bindings"])):
        for name, h in names.items():
            require(audit.hashfile(root / name) == h, "Changed " + name)
    prep = audit.read(DATA / "preparation.json")
    for name, h in prep["originals"].items():
        require(audit.hashfile(ROOT / name) == h, "Original corpus changed")
    corpus = next(
        ROOT / name for name in prep["originals"] if name.endswith(".jsonl.gz")
    )
    glyphs = next(
        ROOT / name for name in prep["originals"] if name.endswith(".parquet")
    )
    # Original JSONL line + group ordinal -> exact positional metadata.
    sources = {s: read_lines(DATA / (s + ".sources.jsonl.gz")) for s in ("dev", "test")}
    train_sources = read_lines(DATA / "train.sources.jsonl.gz")
    training_ids = {g["id"] for g in train_sources}
    inventories = {2: set(), 4: set()}
    neighborhoods = {}
    missing = {"", "?", "？", "□", "〓", "�", "未識", "未知", "unknown", "null", "n/a"}
    wanted = defaultdict(list)
    for r in train_sources:
        wanted[r["line"]].append(r)
    for srcs in sources.values():
        for r in srcs:
            wanted[r["line"]].append(r)
    gold = {}
    addresses = {}
    needed = set()
    with gzip.open(corpus, "rb") as f:
        for line, raw in enumerate(f):
            if line not in wanted:
                continue
            p = json.loads(raw)
            for r in wanted[line]:
                g = p["groups"][r["group"]]
                require(
                    r["piece"] == p["piece"] and len(g["signs"]) == r["positions"],
                    "Original group differs",
                )
                k = r["mask_start"]
                sequence = tuple(
                    v["label"]
                    if isinstance(v["label"], str)
                    and v["label"].strip().casefold() not in missing
                    else None
                    for v in g["signs"]
                )
                if r["id"] in training_ids:
                    for n, inventory in inventories.items():
                        inventory.update(
                            run
                            for run in zip(*(sequence[i:] for i in range(n)))
                            if all(run)
                        )
                    continue
                neighborhoods[r["id"]] = sequence[k - 1 : k + 3]
                hidden = g["signs"][k : k + 2]
                gold[r["id"]] = [v["label"] for v in hidden]
                addresses[r["id"]] = [
                    (v["glyph_id"], p["piece"], g["kind"], v["label"], v["char"])
                    for v in hidden
                ]
                needed.update(addresses[r["id"]])
    original_bits = {}
    fields = ["glyph_id", "piece", "group_kind", "label", "char", "bits"]
    for batch in pq.ParquetFile(glyphs).iter_batches(
        columns=fields, batch_size=4096, use_threads=False
    ):
        for *loc, bits in zip(
            *(batch.column(i).to_pylist() for i in range(len(fields))), strict=True
        ):
            key = tuple(loc)
            if key in needed:
                require(
                    original_bits.setdefault(key, bits) == bits and any(bits),
                    "Ambiguous root crop",
                )
    require(original_bits.keys() == needed, "Missing native references")
    catalog = audit.read(BASE / "catalog.json")
    train = audit.read(DATA / "train.exemplars.json")
    results = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        summary = audit.read(PUBLIC / (split + ".result.json"))
        require(summary["freeze_sha256"] == freeze_sha, "Score release changed")
        for name, h in summary["files"].items():
            require(audit.hashfile(PUBLIC / name) == h, "Score artifact changed")
        cases = audit.read(BASE / (prefix + "emissions.json"))["cases"]
        led = read_lines(PUBLIC / (split + ".scores.jsonl.gz"))
        pairs = defaultdict(lambda: defaultdict(list))
        arm_counts = defaultdict(Counter)
        first = {"first_gain": None, "first_loss": None}
        checked_images = 0
        joint_vs_marginal = Counter()
        with ZipFile(BASE / (prefix + "pixels.zip")) as z, ZipFile(
            PUBLIC / (split + ".specimens.zip")
        ) as specimens:
            for c, s, r in zip(cases, sources[split], led, strict=True):
                ident = c["id"]
                require(ident == s["id"] == r["id"], "Enrollment order changed")
                true = gold[ident]
                bits = [original_bits[addr] for addr in addresses[ident]]
                require(
                    r["targets"] == true
                    and r["readings"] == [a[-1] for a in addresses[ident]]
                    and r["target_bits_sha256"]
                    == [sha256(b).hexdigest() for b in bits],
                    "Reference mismatch",
                )
                window = neighborhoods[ident]
                require(
                    r["pair_seen"] == (tuple(true) in inventories[2])
                    and r["local_phrase"]
                    == (
                        "unclassifiable"
                        if None in window
                        else "seen"
                        if window in inventories[4]
                        else "unseen"
                    ),
                    "Positional training phrase differs",
                )
                wins = {}
                for arm in ARMS:
                    a = c["arms"][arm]
                    if a is None:
                        require(
                            arm == "exchanged" and r["arms"][arm] is None,
                            "Unexpected omission",
                        )
                        continue
                    painted = ink(z.read(a["png"] + ".png"))
                    require(
                        [sha256(b).hexdigest() for b in painted]
                        == [train[v]["bits_sha256"] for v in a["labels"]],
                        "Native answer mismatch",
                    )
                    checked_images += 1
                    i, j = (x == y for x, y in zip(true, a["labels"], strict=True))
                    t1, t2 = a["topk"]
                    m = dict(
                        both=i and j,
                        left=i,
                        right=j,
                        either=i or j,
                        signs=int(i) + int(j),
                        marginal_left=t1[0] == true[0],
                        marginal_right=t2[0] == true[1],
                        top5_left=true[0] in t1,
                        top5_right=true[1] in t2,
                        joint_top5=true in [v["labels"] for v in a["top_pairs"]],
                    )
                    require(
                        m == r["arms"][arm]
                        and r["oov"] == sum(v not in catalog for v in true),
                        "Grade mismatch",
                    )
                    arm_counts[arm].update(m)
                    wins[arm] = int(i and j)
                learned = c["arms"]["learned"]
                alternative = [lst[0] for lst in learned["topk"]]
                jhit = learned["labels"] == true
                mhit = alternative == true
                joint_vs_marginal.update(
                    dict(
                        groups=1,
                        different_predictions=alternative != learned["labels"],
                        joint_exact=jhit,
                        composed_marginals_exact=mhit,
                        joint_only=jhit and not mhit,
                        marginals_only=mhit and not jhit,
                        both_exact=jhit and mhit,
                        neither_exact=not (jhit or mhit),
                    )
                )
                for ctrl in ARMS[1:]:
                    if ctrl in wins:
                        pairs[ctrl][s["piece"]].append((wins["learned"], wins[ctrl]))
                if wins["learned"] != wins["optical_count"]:
                    kind = "first_gain" if wins["learned"] else "first_loss"
                    if first[kind] is None:
                        first[kind] = ident
                        info = summary["specimens"][kind]
                        require(
                            info["id"] == ident and info["reference"] == true,
                            "Specimen selection differs",
                        )
                        for role, h in (
                            ("source", c["source"]),
                            ("learned", c["arms"]["learned"]["png"]),
                            ("optical_count", c["arms"]["optical_count"]["png"]),
                        ):
                            require(
                                specimens.read(kind + "/" + role + ".png")
                                == z.read(h + ".png"),
                                "Altered specimen PNG",
                            )
                        require(
                            ink(specimens.read(kind + "/reference.png")) == tuple(bits),
                            "Wrong native hidden pair",
                        )
        require(
            dict(joint_vs_marginal) == summary["learned_joint_vs_composed_marginals"],
            "Marginal pair recount differs",
        )
        for arm, counts in arm_counts.items():
            require(dict(counts) == summary["arms"][arm]["totals"], "Totals differ")
        for kind, ident in first.items():
            require(ident or summary["specimens"][kind] is None, "Unexpected specimen")
        for control, by_piece in pairs.items():
            comp = summary["paired"][control]
            tally = Counter(
                ("neither", "losses", "gains", "common")[2 * x + y]
                for g in by_piece.values()
                for x, y in g
            )
            require(tally == Counter(comp["counts"]), "Different paired transitions")
            differences = np.array(
                [
                    sum(x - y for x, y in by_piece[p]) / len(by_piece[p])
                    for p in sorted(by_piece)
                ]
            )
            rng = np.random.Generator(np.random.PCG64(20261208))
            bootstrap = np.array(
                [
                    rng.choice(differences, size=len(differences), replace=True).mean()
                    for _ in range(10000)
                ]
            )
            require(
                np.allclose(
                    np.quantile(bootstrap, [0.025, 0.975]),
                    comp["interval"],
                    rtol=0,
                    atol=1e-12,
                )
                and abs(float(differences.mean()) - comp["delta"]) < 1e-12,
                "Piece bootstrap disagrees",
            )
        results[split] = dict(
            groups=len(cases),
            pieces=len({s["piece"] for s in sources[split]}),
            raw_hidden_positions=2 * len(cases),
            native_answer_instances=checked_images,
            original_first_transitions=first,
            result_sha256=audit.hashfile(PUBLIC / (split + ".result.json")),
        )
    result = dict(
        freeze_sha256=freeze_sha,
        original_file_pins=prep["originals"],
        distinct_native_addresses=len(needed),
        cohorts=results,
        code_sha256=audit.hashfile(__file__),
    )
    audit.save(PUBLIC / "recount.json", audit.encode(result))
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    recount(p.parse_args().freeze_sha256)
