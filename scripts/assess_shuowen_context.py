"""Restore frozen quotation states, score their supplied openings and prepare blind readings."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import math
import secrets
from zipfile import ZipFile
from pathlib import Path

import numpy as np
from PIL import Image
from ilm.shuowen_context_reader import Model
from ilm.seal_radical_choice import CandidateScorer
from scripts.assess_seal_gloss_meanings import ROLES, RUBRIC
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_seal_gloss_data as old, shuowen_usage_data as data
from scripts.reserve_shuowen_context import (
    OUT,
    PRIOR,
    PREP,
    PROTOCOL,
    entries,
    rank,
    sha,
)
from scripts.review_tla_translation import zip_bytes
from scripts.review_visual_usage import h
from scripts.score_visual_derivative import zipped_rows
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss

PANEL = OUT / "reservation.json"
PIN = "3bd23b70efda1ca920851125e733281cdc5913b514feb5d6ab8de466178ed38d"
NATIVE = OUT.with_name("shuowen_context_reading")
PREVIOUS = OUT.with_name("seal_radical_reading")
OLD_PIN = "f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c"
PRIVATE = Path("artifacts/shuowen_context_assessment")
FIT = Path("models/shuowen_context_reader/fit.json")
MODES = ("ordered", "image", "exchanged", "bag", "context")
REVIEW = ("ordered", "image", "exchanged", "archived")
SPLITS = ("dev", "test")
FREE_CONTEXT = ("source", "context", "head", "opening", "xu_text", "target_png")


def pin(path):
    return sha(path.read_bytes())


def physical(raw):
    with Image.open(BytesIO(raw)) as im:
        require(
            im.mode == "L" and im.height == 32 and im.width % 32 == 0,
            "Invalid physical strip",
        )
        return [
            sha(im.crop((x, 0, x + 32, 32)).tobytes().translate(data.INVERT))
            for x in range(0, im.width, 32)
        ]


def load(pin_native):
    require(pin(PANEL) == PIN, "Changed panel")
    needed = {
        s + "." + suffix
        for s in SPLITS
        for suffix in ("emissions.jsonl.gz", "pixels.zip")
    }
    seal = old.verify_release(
        NATIVE / "freeze.json",
        pin_native,
        needed | {"cost.json"},
        [p.resolve() for p in (PREP, PANEL, FIT, PROTOCOL)],
    )
    old.verify_release(PREVIOUS / "freeze.json", OLD_PIN, needed, [])
    reservation = read(PANEL)
    records = {}
    images = {}
    historical = {}
    for s in SPLITS:
        archived = {r["id"]: r for r in entries(PREVIOUS / (s + ".emissions.jsonl.gz"))}
        with ZipFile(PREVIOUS / (s + ".pixels.zip")) as prev, ZipFile(
            NATIVE / (s + ".pixels.zip")
        ) as z:
            require(
                len(z.namelist()) == len(set(z.namelist())), "Duplicate image member"
            )
            for name in z.namelist():
                raw = z.read(name)
                require(
                    name in (sha(raw) + ".png", sha(raw) + ".jpg"),
                    "Incorrect native bytes",
                )
                images[name] = raw
            for r, source, res in zip(
                entries(NATIVE / (s + ".emissions.jsonl.gz")),
                data.inputs(s),
                reservation["cases"][s],
                strict=True,
            ):
                require(
                    all(
                        r[k] == source[k] == res[k]
                        for k in (
                            "id",
                            "split",
                            "ordinal",
                            "group",
                            "source",
                            "context",
                        )
                    )
                    and r["donor_id"] == res["donor_id"],
                    "Detached native row",
                )
                require(
                    images[r["source"] + ".jpg"] == source["jpeg"]
                    and images[r["context"] + ".png"] == source["context_png"],
                    "Different original image",
                )
                past = archived[r["id"]]
                require(
                    all(r[k] == past[k] for k in ("source", "group", "split"))
                    and past["q"] == r["arms"]["ordered"]["state"]["q"],
                    "Original optical state differs",
                )
                historical[r["id"]] = past["arms"]["radical"]
                key = historical[r["id"]]["png"]
                if key:
                    raw = prev.read(key + ".png")
                    require(sha(raw) == key, "Old answer bytes")
                    images[key + ".png"] = raw
                require(set(r["arms"]) == set(MODES), "Missing arm")
                records[r["id"]] = r
    for r in records.values():
        donor = records[r["donor_id"]]
        require(donor["context"] == r["donor_context"], "Detached exchanged strip")
        for a, o in r["arms"].items():
            st = o["state"]
            cue = donor if a == "exchanged" else r
            keys = (
                []
                if a == "image"
                else [
                    None if k == data.MASK_KEY else k
                    for k in physical(images[cue["context"] + ".png"])
                ]
            )
            require(
                st["context_keys"] == keys and st["mode"] == a, "Incorrect cue state"
            )
            require(
                st["q"]
                == (None if a == "context" else r["arms"]["ordered"]["state"]["q"]),
                "Incorrect photo posterior",
            )
            require(
                physical(images[o["png"] + ".png"])[:-1] == o["body_keys"],
                "Changed free physical body",
            )
    return seal, reservation, records, images, historical


def get_truth(pin_native, records, images):
    targets = {
        r["id"]: r for split in SPLITS for r in data.references(split, pin_native)
    }
    require(records.keys() == targets.keys(), "Incomplete reference join")
    for sid, g in targets.items():
        require(
            all(
                g[k] == records[sid][k]
                for k in ("id", "source", "group", "split", "ordinal", "context")
            ),
            "Detached edition",
        )
        if g["target_png"]:
            raw = g["target_png_bytes"]
            require(
                sha(raw) == g["target_png"]
                and physical(raw) == g["target_keys"]
                and g["body_keys"] == g["target_keys"][:-1],
                "Incorrect target image",
            )
            images[g["target_png"] + ".png"] = raw
    return targets


def packets(pin_native, reservation, records, images, historical, targets):
    editions = {r["id"]: r for r in old.codh.xu_entries()}
    rows = []
    bank = {}
    for split in SPLITS:
        for ordinal, sid in enumerate(reservation["free_panel"][split]):
            r, g = records[sid], targets[sid]
            xu = editions[g["xu_id"]]
            require(
                compact_gloss(xu["text"]) == g["gloss"]
                and xu["radical"] == g["radical"],
                "Detached edition text",
            )
            arms = {}
            for a in REVIEW:
                v = historical[sid] if a == "archived" else r["arms"][a]
                arms[a] = {k: v[k] for k in ("gloss", "png", "stop")}
            row = {k: r[k] for k in ("id", "source", "context", "group", "split")}
            row.update(
                ordinal=ordinal,
                head=xu["char"],
                opening=g["gloss"],
                xu_text=xu["text"],
                target_png=g["target_png"],
                arms=arms,
            )
            rows.append(row)
            for name in [r["source"] + ".jpg", r["context"] + ".png"] + [
                k + ".png"
                for k in [g["target_png"], *(v["png"] for v in arms.values())]
                if k
            ]:
                bank[name] = images[name]
    save(PRIVATE / "keys/rows.jsonl.gz", zipped_rows(rows))
    archive = zip_bytes(bank)
    seals = {}
    for role in ROLES:
        seed = PRIVATE / "keys" / (role + ".seed")
        if not seed.exists():
            save(seed, secrets.token_bytes(32))
            seed.chmod(0o600)
        salt = seed.read_bytes()
        cards = []
        for r in rows:
            seen = set()
            for v in r["arms"].values():
                key = (v["gloss"], v["png"])
                if key in seen:
                    continue
                seen.add(key)
                card_id = h(salt, r["id"], str(key))
                cards.append(
                    dict(
                        id=card_id,
                        answer=v["gloss"],
                        answer_png=v["png"],
                        **{k: r[k] for k in FREE_CONTEXT},
                    )
                )
        where = PRIVATE / role
        save(where / "crops.zip", archive)
        save(
            where / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda c: c["id"]),
                    rubric=RUBRIC
                    + " Inspect the masked quotation PNG and supplied target/answer strip if available. Assess the Xu opening, not a translation of the quotation.",
                    crops_sha256=sha(archive),
                    credit="NIJL, CODH/DHII and Kyoto University, TE00039 (CC BY-SA 4.0). Xu Shen, revised by Xu Xuan and colleagues, transcription from Shuowen.org (Apache-2.0).",
                )
            ),
        )
        seals[role] = dict(
            packet=pin(where / "packet.json"), crops=sha(archive), cards=len(cards)
        )
    save(
        OUT / "packet_seal.json",
        encode(
            dict(
                native=pin_native,
                reservation=PIN,
                rows=pin(PRIVATE / "keys/rows.jsonl.gz"),
                reviewers=seals,
            )
        ),
    )
    print("Masked panels", seals)


def diagnostic_pairs(ids, targets):
    buckets = defaultdict(list)
    for sid in ids:
        buckets[targets[sid]["radical"]].append(sid)
    pairs = []
    for radical, bucket in sorted(buckets.items()):
        while bucket:
            first = bucket.pop(0)
            idx = next(
                (
                    i
                    for i, sid in enumerate(bucket)
                    if targets[first]["gloss"] != targets[sid]["gloss"]
                ),
                None,
            )
            if idx is not None:
                pairs.append([first, bucket.pop(idx)])
    return pairs


def assign(costs):
    a, b, c, d = costs
    intact = math.inf if a is None or d is None else math.fsum([a, d])
    swap = math.inf if b is None or c is None else math.fsum([b, c])
    return (
        0.5 if intact == swap or abs(intact - swap) <= 1e-10 else float(intact < swap)
    )


def summarize(rows):
    results = {}
    for mode in (*MODES, "archived", "overlap"):
        scores = [r["decisions"][mode] for r in rows]
        count = Counter(scores)
        results[mode] = dict(
            correct=count[1.0],
            tied=count[0.5],
            wrong=count[0.0],
            points=sum(scores),
            pairs=len(rows),
        )
    contrasts = {}
    for mode in ("image", "exchanged", "bag", "context", "overlap", "archived"):
        d = np.array([r["decisions"]["ordered"] - r["decisions"][mode] for r in rows])
        if len(d):
            sample = np.random.Generator(np.random.PCG64(20261221)).integers(
                len(d), size=(10000, len(d))
            )
            contrasts[mode] = dict(
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                tied=int((d == 0).sum()),
                delta=float(d.mean()),
                interval=np.percentile(d[sample].mean(1), [2.5, 97.5]).tolist(),
            )
    finite = [r for r in rows if all(c is not None for c in r["costs"]["archived"])]
    return dict(
        modes=results,
        ordered_minus=contrasts,
        all_four_archived_positive=len(finite),
        archived_on_all_four_positive=Counter(
            str(r["decisions"]["archived"]) for r in finite
        ),
    )


def numerical(pin_native, seal, reservation, records, targets, historical):
    model = Model.load()
    previous = CandidateScorer.load()
    require(
        list(model.radicals) == seal["radicals"] == list(previous.radicals),
        "Older radical order differs",
    )
    fit = entries(data.PUBLIC / "fit.jsonl.gz")
    fit_cues = {r["context"] for r in fit}
    fit_gloss = {r["gloss"] for r in old.train()}
    exact = []
    for sid, r in records.items():
        g = targets[sid]
        o = r["arms"]
        for a, v in o.items():
            require(
                physical(model.ink.render(v["gloss"]))
                == v["body_keys"] + [model.ink.keys["也"]]
                and sha(model.ink.render(v["gloss"])) == v["png"],
                "Optical free answer mismatch",
            )
            require(
                abs(model.score(v["state"], v["body_keys"]) - v["bits"]) < 1e-10,
                "Free answer score differs",
            )
        arms = {}
        for a, v in {**o, "archived": historical[sid]}.items():
            text = v["gloss"]
            arms[a] = dict(
                gloss=text,
                stop=v["stop"],
                png=v["png"],
                wording_seen=text in fit_gloss,
                exact=v["stop"] == "complete" and text == g["gloss"],
                exact_png=v["png"] is not None and v["png"] == g["target_png"],
            )
        exact.append(
            dict(
                id=sid,
                split=r["split"],
                group=r["group"],
                source=r["source"],
                context=r["context"],
                quote_seen=r["context"] in fit_cues,
                xu_id=g["xu_id"],
                gloss=g["gloss"],
                radical=g["radical"],
                body_keys=g["body_keys"],
                unseen_body=[k for k in g["body_keys"] if k not in model.index],
                target_missing=g["target_missing"],
                target_png=g["target_png"],
                target_wording_seen=g["gloss"] in fit_gloss,
                arms=arms,
            )
        )
    all_pairs = []
    results = {}
    for split in SPLITS:
        ids = sorted(
            (r["id"] for r in exact if r["split"] == split),
            key=lambda sid: (rank("pair", split, sid), sid.encode()),
        )
        result = {}
        for kind, pairs in (
            ("primary", reservation["pairs"][split]),
            ("within_radical", diagnostic_pairs(ids, targets)),
        ):
            block = []
            for pair in pairs:
                costs = defaultdict(list)
                valid = True
                for sid in pair:
                    r = records[sid]
                    for cid in pair:
                        g = targets[cid]
                        body = g["body_keys"]
                        available = bool(body) and None not in body
                        valid = valid and available
                        for mode in MODES:
                            costs[mode].append(
                                model.score(r["arms"][mode]["state"], body)
                                if available
                                else None
                            )
                        mass = previous.mass(
                            r["arms"]["ordered"]["state"]["q"], g["gloss"]
                        )
                        costs["archived"].append(-math.log2(mass) if mass > 0 else None)
                        visible = set(r["arms"]["ordered"]["state"]["context_keys"]) - {
                            None
                        }
                        costs["overlap"].append(-sum(k in visible for k in body))
                decisions = {
                    m: (assign(c) if valid or m == "archived" else 0.5)
                    for m, c in costs.items()
                }
                row = dict(
                    split=split,
                    kind=kind,
                    ids=pair,
                    targets=[targets[s]["gloss"] for s in pair],
                    any_exposed_quote=any(
                        records[s]["context"] in fit_cues for s in pair
                    ),
                    costs=dict(costs),
                    decisions=decisions,
                    physical_targets_available=valid,
                )
                block.append(row)
            all_pairs.extend(block)
            stats = summarize(block)
            stats["unpaired"] = [
                i for i in ids if i not in {j for p in pairs for j in p}
            ]
            stats["quote_exposure"] = {
                str(seen): summarize(
                    [r for r in block if r["any_exposed_quote"] == seen]
                )["modes"]
                for seen in (True, False)
            }
            result[kind] = stats
        e = [r for r in exact if r["split"] == split]
        new = [k for r in e for k in r["unseen_body"] if k]
        result["free"] = {
            a: dict(
                whole_wording=sum(v["arms"][a]["exact"] for v in e),
                native_png=sum(v["arms"][a]["exact_png"] for v in e),
                novel_outputs=sum(not v["arms"][a]["wording_seen"] for v in e),
                distinct=len({v["arms"][a]["gloss"] for v in e}),
                stops=Counter(v["arms"][a]["stop"] for v in e),
            )
            for a in (*MODES, "archived")
        }
        result.update(
            cases=len(e),
            seen_quote=sum(r["quote_seen"] for r in e),
            unseen_glyph_positions=len(new),
            unseen_glyph_types=len(set(new)),
            unseen_glyph_targets=sum(bool(r["unseen_body"]) for r in e),
            target_cells=sum(len(r["body_keys"]) for r in e),
            unrenderable=sum(bool(r["target_missing"]) for r in e),
            novel_target_wordings=sum(not r["target_wording_seen"] for r in e),
        )
        result["passes"] = all(
            result["primary"]["ordered_minus"][b]["interval"][0] > 0
            for b in ("image", "exchanged")
        )
        results[split] = result
    for name, rows in (("exact.jsonl.gz", exact), ("pairs.jsonl.gz", all_pairs)):
        save(OUT / name, zipped_rows(rows))
    summary = dict(
        native=pin_native,
        archived=OLD_PIN,
        reservation=PIN,
        protocol=pin(PROTOCOL),
        fit=pin(FIT),
        body_inventory=len(model.index),
        splits=results,
        passes=all(v["passes"] for v in results.values()),
        files={
            k: pin(OUT / k)
            for k in ("exact.jsonl.gz", "pairs.jsonl.gz", "packet_seal.json")
        },
    )
    save(OUT / "numerical.json", encode(summary))
    print(pin(OUT / "numerical.json"), summary["passes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_sha256")
    args = parser.parse_args()
    seal, reservation, records, images, historical = load(args.native_sha256)
    targets = get_truth(args.native_sha256, records, images)
    packets(args.native_sha256, reservation, records, images, historical, targets)
    numerical(args.native_sha256, seal, reservation, records, targets, historical)
