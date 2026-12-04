"""Authenticate both native releases before attaching either edition's sign labels."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile, ZipInfo

import numpy as np
import regex

from scripts import assess_visual_usage as audit
from scripts.etym import obimd_gap_data as data
from scripts.reserve_obimd_sign_pair import (
    DATA,
    PROTOCOL,
    PROTOCOL_SHA,
    PUBLIC,
    ROOT,
    checked,
    donors,
    read_native,
    verify_source,
)

RELEASE = ROOT / "references/evidence/obimd_sign_pair"
FREEZE = RELEASE / "freeze.json"
SPLITS = {"dev": "", "test": "test_"}
ORDINARY = ("learned", "optical_count", "position_frequency")
ARMS = ORDINARY + ("exchanged",)
require = audit.require


def image_bytes(archive, digest):
    raw = archive.read(digest + ".png")
    require(sha256(raw).hexdigest() == digest, "Image digest mismatch")
    return raw


def check_answer(a, pixels, exemplars, mask, mode):
    labels = a["labels"]
    require(
        len(labels) == 2 and a["mode"] == mode and a["mask"] == mask,
        "Incorrect output provenance",
    )
    require(
        pixels == [("ink", exemplars[label]) for label in labels],
        "Displayed answer differs from FIT exemplar",
    )
    ranked = [tuple(item["labels"]) for item in a["top_pairs"]]
    require(
        ranked[0] == tuple(labels)
        and len(ranked) == min(5, len(exemplars) ** 2)
        and all(
            len(pair) == 2 and all(k in exemplars for k in pair) for pair in ranked
        ),
        "Invalid joint ranking",
    )
    groups = [(ranked, [r["logp"] for r in a["top_pairs"]])]
    require(len(a["topk"]) == len(a["topk_logp"]) == 2, "Missing marginal")
    for keys, logs in zip(a["topk"], a["topk_logp"], strict=True):
        require(
            len(keys) == min(5, len(exemplars)) and set(keys) <= exemplars.keys(),
            "Invalid marginal ranking",
        )
        groups.append((keys, logs))
    for keys, logs in groups:
        require(
            len(keys) == len(set(keys)) == len(logs)
            and np.isfinite(logs).all()
            and max(logs) <= 1e-6
            and all(x >= y for x, y in zip(logs, logs[1:])),
            "Malformed top-five log probabilities",
        )


def authenticate(freeze_sha):
    seal = json.loads(checked(FREEZE, freeze_sha))
    checked(PROTOCOL, PROTOCOL_SHA)
    req = {"catalog.json"} | {
        p + name
        for p in SPLITS.values()
        for name in ("emissions.json", "pixels.zip", "graph.json")
    }
    require(req <= seal["files"].keys(), "Both cohorts must be frozen")
    for root, mapping in ((ROOT, seal["bindings"]), (RELEASE, seal["files"])):
        for name, h in mapping.items():
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and audit.hashfile(root / name) == h,
                "Changed release dependency " + name,
            )
    for path in (
        PROTOCOL,
        DATA / "preparation.json",
        *(PUBLIC / (p + "reservation.json") for p in SPLITS.values()),
    ):
        require(
            str(path.relative_to(ROOT)) in seal["bindings"], "Missing release binding"
        )
    exemplars = data.exemplars()
    catalog = audit.read(RELEASE / "catalog.json")
    require(set(catalog) == set(exemplars), "Incomplete FIT catalog")
    cohorts = {}
    for split, prefix in SPLITS.items():
        roster = audit.read(PUBLIC / (prefix + "reservation.json"))
        require(
            roster["protocol_sha256"] == PROTOCOL_SHA
            and roster["preparation_sha256"]
            == audit.hashfile(DATA / "preparation.json")
            and roster["split"] == split,
            "Incorrect reservation",
        )
        cases = audit.read(RELEASE / (prefix + "emissions.json"))["cases"]
        index = {c["id"]: c for c in cases}
        linked = donors(roster["cases"])
        require(
            len(index) == len(cases) == roster["groups"] and cases,
            "Repeated or missing cases",
        )
        with ZipFile(RELEASE / (prefix + "pixels.zip")) as z:
            names = z.namelist()
            require(len(names) == len(set(names)), "Duplicate PNG members")
            for name in names:
                require(
                    name.endswith(".png")
                    and sha256(z.read(name)).hexdigest() + ".png" == name,
                    "Unauthenticated archive member",
                )
            for label, h in catalog.items():
                require(
                    read_native(image_bytes(z, h)) == [("ink", exemplars[label])],
                    "Incorrect catalog image",
                )
            for c, r, src in zip(
                cases, roster["cases"], data.inputs(split), strict=True
            ):
                require(
                    all(c[k] == v for k, v in r.items())
                    and src.id == c["id"]
                    and src.png == image_bytes(z, c["source"])
                    and c["donor_id"] == linked[c["id"]],
                    "Changed cohort/order, input or donor",
                )
                verify_source(src.png, c["length"], c["mask"])
                require(set(c["arms"]) == set(ARMS), "Unexpected arm set")
                for arm in ORDINARY:
                    a = c["arms"][arm]
                    check_answer(
                        a,
                        read_native(image_bytes(z, a["png"])),
                        exemplars,
                        c["mask"],
                        arm,
                    )
                donor = c["donor_id"]
                require(
                    c["arms"]["exchanged"]
                    == (index[donor]["arms"]["learned"] if donor else None),
                    "Exchange does not reuse donor output and ranks",
                )
        cohorts[split] = cases
    return cohorts, exemplars


def reading_kind(char):
    if char is None or char == "":
        return "unmapped"
    require(len(char) == 1, "Unexpected non-scalar reading")
    if unicodedata.category(char) == "Co":
        return "private_use"
    return "mapped_han" if regex.fullmatch(r"\p{Script=Han}", char) else "mapped_other"


def train_phrases():
    pairs, four = set(), set()
    for g in data.train_sequences():
        seq = g.labels
        for n, inventory in ((2, pairs), (4, four)):
            inventory.update(
                seq[i : i + n]
                for i in range(len(seq) - n + 1)
                if None not in seq[i : i + n]
            )
    return pairs, four


def marks(arm, target):
    left, right = (a == b for a, b in zip(arm["labels"], target, strict=True))
    return dict(
        both=left and right,
        left=left,
        right=right,
        either=left or right,
        signs=int(left) + int(right),
        joint_top5=any(tuple(r["labels"]) == target for r in arm["top_pairs"]),
        marginal_left=arm["topk"][0][0] == target[0],
        marginal_right=arm["topk"][1][0] == target[1],
        top5_left=target[0] in arm["topk"][0],
        top5_right=target[1] in arm["topk"][1],
    )


def arm_summary(rows, arm):
    eligible = [r for r in rows if r["arms"][arm] is not None]
    totals = Counter()
    pieces = defaultdict(list)
    for r in eligible:
        v = r["arms"][arm]
        totals.update(v)
        pieces[r["piece"]].append(v["both"])
    return dict(
        groups=len(eligible),
        pieces=len(pieces),
        totals=dict(totals),
        piece_mean_both=float(np.mean([np.mean(h) for h in pieces.values()]))
        if pieces
        else None,
    )


def paired(rows, control):
    pieces = defaultdict(list)
    bins = Counter(dict(gains=0, losses=0, common=0, neither=0))
    for r in rows:
        a, b = r["arms"]["learned"], r["arms"][control]
        if b is None:
            continue
        x, y = a["both"], b["both"]
        bins[("neither", "losses", "gains", "common")[int(x) * 2 + int(y)]] += 1
        pieces[r["piece"]].append((x, y))
    if not pieces:
        return dict(groups=0, pieces=0, counts=bins, delta=None, interval=None)
    rates = np.array(
        [np.mean(pieces[p], axis=0) for p in sorted(pieces, key=str.encode)]
    )
    changes = rates[:, 0] - rates[:, 1]
    rng = np.random.Generator(np.random.PCG64(20261208))
    n = len(changes)
    boot = np.concatenate(
        [changes[rng.integers(0, n, size=(100, n))].mean(axis=1) for _ in range(100)]
    )
    return dict(
        groups=sum(bins.values()),
        pieces=n,
        counts=bins,
        learned=float(rates[:, 0].mean()),
        control=float(rates[:, 1].mean()),
        delta=float(changes.mean()),
        interval=np.percentile(boot, [2.5, 97.5]).tolist(),
    )


def write_specimen(out, z, name, c, ref):
    target = data.reply(ref.target_bits)
    require(
        read_native(target) == [("ink", b) for b in ref.target_bits],
        "Wrong reference crop order",
    )
    addresses = {}
    for role, raw in (
        ("source", image_bytes(z, c["source"])),
        ("reference", target),
        *((a, image_bytes(z, c["arms"][a]["png"])) for a in ORDINARY[:2]),
    ):
        path = name + "/" + role + ".png"
        out.writestr(ZipInfo(path), raw)
        addresses[role] = {"member": path, "sha256": sha256(raw).hexdigest()}
    return dict(
        id=c["id"],
        piece=c["piece"],
        group=c["group"],
        mask=c["mask"],
        glyph_ids=ref.glyph_ids,
        parquet_rows=ref.parquet_rows,
        reference=ref.targets,
        readings=ref.readings,
        learned=c["arms"]["learned"]["labels"],
        optical_count=c["arms"]["optical_count"]["labels"],
        images=addresses,
        credit="KLOBIP/OBIMD, CC BY 4.0; native 64 × 64 facsimile hand-copy crops.",
    )


def score(split, cases, freeze_sha, exemplars, phrases):
    pairs, four = phrases
    rows, specimens = [], {"first_gain": None, "first_loss": None}
    buf = BytesIO()
    lengths = {a: Counter() for a in ARMS}
    refs = data.references(split, freeze_path=FREEZE, freeze_sha256=freeze_sha)
    with ZipFile(RELEASE / (SPLITS[split] + "pixels.zip")) as z, ZipFile(
        buf, "w"
    ) as images:
        for c, ref in zip(cases, refs, strict=True):
            k = c["mask"]
            t = tuple(ref.targets)
            require(
                ref.id == c["id"]
                and len(ref.labels) == c["length"]
                and ref.mask_start == k
                and t == ref.labels[k : k + 2]
                and len(t) == 2
                and all(t)
                and len(ref.target_bits) == 2
                and all(len(b) == 512 and any(b) for b in ref.target_bits),
                "Malformed hidden pair or reference alignment",
            )
            local = ref.labels[k - 1 : k + 3]
            r = {
                key: c[key]
                for key in (
                    "id",
                    "piece",
                    "group",
                    "component",
                    "length",
                    "mask",
                    "source",
                    "donor_id",
                )
            }
            r.update(
                targets=t,
                readings=ref.readings,
                reading_classes=tuple(map(reading_kind, ref.readings)),
                target_bits_sha256=[sha256(b).hexdigest() for b in ref.target_bits],
                oov=sum(x not in exemplars for x in t),
                pair_seen=t in pairs,
                local_phrase=(
                    "unclassifiable"
                    if None in local
                    else "seen"
                    if local in four
                    else "unseen"
                ),
                arms={
                    a: marks(c["arms"][a], t) if c["arms"][a] else None for a in ARMS
                },
            )
            for a, answer in c["arms"].items():
                if answer is not None:
                    rank_sizes = (
                        len(answer["top_pairs"]),
                        *(len(v) for v in answer["topk"]),
                    )
                    lengths[a][",".join(map(str, rank_sizes))] += 1
            r["reading_pair"] = "+".join(r["reading_classes"])
            rows.append(r)
            x, y = (r["arms"][a]["both"] for a in ORDINARY[:2])
            name = "first_gain" if x else "first_loss"
            if x != y and specimens[name] is None:
                specimens[name] = write_specimen(images, z, name, c, ref)
    ledger = PUBLIC / (split + ".scores.jsonl.gz")
    archive = PUBLIC / (split + ".specimens.zip")
    audit.save(
        ledger, gzip.compress(b"".join(data.compact(r) + b"\n" for r in rows), mtime=0)
    )
    audit.save(archive, buf.getvalue())
    strata = {}
    for key in ("oov", "pair_seen", "local_phrase", "reading_pair"):
        subsets = defaultdict(list)
        for r in rows:
            subsets[str(r[key])].append(r)
        strata[key] = {
            v: {a: arm_summary(s, a) for a in ARMS} for v, s in subsets.items()
        }
    by_reading = {a: defaultdict(Counter) for a in ARMS}
    for r in rows:
        for a, m in r["arms"].items():
            if m is not None:
                for pos, kind in zip(
                    ("left", "right"), r["reading_classes"], strict=True
                ):
                    by_reading[a][kind].update(
                        dict(
                            signs=1,
                            rendered_correct=m[pos],
                            marginal_correct=m["marginal_" + pos],
                            marginal_top5=m["top5_" + pos],
                        )
                    )
    comp = {a: paired(rows, a) for a in ARMS[1:]}
    marginal_pair = Counter(
        dict(
            groups=len(rows),
            different_predictions=0,
            joint_exact=0,
            composed_marginals_exact=0,
            joint_only=0,
            marginals_only=0,
            both_exact=0,
            neither_exact=0,
        )
    )
    for c, r in zip(cases, rows, strict=True):
        arm = c["arms"]["learned"]
        marginal = [v[0] for v in arm["topk"]]
        joint = r["arms"]["learned"]["both"]
        composed = tuple(marginal) == tuple(r["targets"])
        marginal_pair["different_predictions"] += arm["labels"] != marginal
        marginal_pair["joint_exact"] += joint
        marginal_pair["composed_marginals_exact"] += composed
        marginal_pair[
            ("neither_exact", "marginals_only", "joint_only", "both_exact")[
                2 * int(joint) + int(composed)
            ]
        ] += 1
    res = dict(
        learned_joint_vs_composed_marginals=marginal_pair,
        split=split,
        freeze_sha256=freeze_sha,
        groups=len(rows),
        pieces=len({r["piece"] for r in rows}),
        components=len({r["component"] for r in rows}),
        addressed_labels=len(exemplars),
        distinct_train_pairs=len(pairs),
        distinct_train_fourgrams=len(four),
        arms={a: arm_summary(rows, a) for a in ARMS},
        paired=comp,
        passes=all(
            comp[a]["interval"] and comp[a]["interval"][0] > 0
            for a in ("optical_count", "exchanged")
        ),
        exchange_unavailable=arm_summary(
            [r for r in rows if r["donor_id"] is None], "learned"
        ),
        strata=strata,
        reading_signs=by_reading,
        rank_lengths_joint_left_right=lengths,
        specimens=specimens,
        files={p.name: audit.hashfile(p) for p in (ledger, archive)},
    )
    audit.save(PUBLIC / (split + ".result.json"), audit.encode(res))
    print(
        split,
        {a: v["totals"].get("both", 0) for a, v in res["arms"].items()},
        comp,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    sha = parser.parse_args().freeze_sha256
    cohorts, exemplars = authenticate(sha)
    phrases = train_phrases()
    for split, cases in cohorts.items():
        score(split, cases, sha, exemplars, phrases)


if __name__ == "__main__":
    main()
