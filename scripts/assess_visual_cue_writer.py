"""Authenticate frozen DEV cue writers, release masked packets, then join sealed ballots."""

import argparse
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import secrets
from zipfile import ZipFile, ZipInfo

import numpy as np

from scripts import assess_visual_usage as a
from scripts import assess_visual_usage_planner as old
from scripts import reserve_visual_cue_assessment as reservation
from scripts import review_visual_usage as masked
from scripts.etym import prepare_kaikki_chinese_senses as data

ARMS = ("true_cue", "swapped_cue", "retrieval", "prior", "exchanged")
TESTED = ("swapped_cue", "retrieval", "exchanged")
PUBLIC = reservation.OUT
PRIVATE = a.ROOT / "artifacts/visual_cue_assessment"
GEN = a.ROOT / "references/evidence/visual_cue_writer"
SEAL = "6a2ed7ae4a31e67fa4c8d1dddc5e4950e475e78913b04d72028628e8f0437857"
OLD_SEAL = "9831e3e3d37320286a56f8df8fdb0ba70ab710c858f32029adee60683780defd"
READERS = ("primary", "secondary")


def archive(gen, seal_sha):
    old.pin(gen / "freeze.json", seal_sha)
    seal = a.read(gen / "freeze.json")
    for n in ("pixels.zip", "emissions.json"):
        old.pin(gen / n, seal["files"][n])
    for path, h in seal["bindings"].items():
        a.require(
            "test.references" not in path and "test.sources" not in path,
            "Unexpected test binding",
        )
        old.pin(a.ROOT / path, h)
    return a.read(gen / "emissions.json")["cases"]


def verify(gen, seal_sha):
    old.pin(PUBLIC / "reservation.json", SEAL)
    roster = a.read(PUBLIC / "reservation.json")
    old.pin(old.PUBLIC / "inputs.json", roster["inputs_sha256"])
    old.pin(data.RECEIPT, roster["preparation_sha256"])
    sources = a.read(old.PUBLIC / "inputs.json")["cases"]
    previous = archive(old.GEN, OLD_SEAL)
    cases = archive(gen, seal_sha)
    pixels = a.read_pixels(gen / "pixels.zip")
    outputs = {
        pixels[f["png"]]
        for c in cases
        for e in c["examples"]
        for f in e["arms"].values()
    }
    seen = {seq for r in data.train() if (seq := tuple(r["gloss"])) in outputs}
    a.require(
        len(cases) == len(sources) == len(previous) == 204, "Incorrect DEV population"
    )
    for c, s, prior in zip(cases, sources, previous, strict=True):
        a.require(
            c["id"] == s["id"] == prior["id"]
            and c["head"] == s["head"] == prior["head"]
            and c["head"] in pixels
            and len(c["examples"]) == 2,
            "Incorrect head or source order",
        )
        for i, (q, src, last) in enumerate(
            zip(c["examples"], s["examples"], prior["examples"], strict=True)
        ):
            a.require(
                q["id"] == src["id"] == last["id"]
                and q["png"] == src["png"] == last["png"]
                and q["png"] in pixels,
                "Changed usage",
            )
            fs = q["arms"]
            a.require(fs.keys() == set(ARMS), "Missing or changed arms")
            for arm, f in fs.items():
                seq = pixels[f["png"]]
                a.require(
                    f["length"] == len(seq)
                    and f["stop"] in ("eos", "cap")
                    and f["verbatim_train"] == (seq in seen),
                    "Invalid reply length, status or TRAIN flag",
                )
                if arm != "retrieval":
                    a.require(
                        len(seq) <= 192 and (f["stop"] != "cap" or len(seq) == 192),
                        "Invalid cap",
                    )
            for arm in ("retrieval", "prior"):
                a.require(
                    all(
                        fs[arm][k] == last["arms"][arm][k]
                        for k in ("png", "stop", "length")
                    ),
                    "Changed frozen comparator " + arm,
                )
            donor = c["examples"][1 - i]
            a.require(
                fs["exchanged"]["donor_id"] == donor["id"]
                and all(
                    fs["exchanged"][k] == donor["arms"]["true_cue"][k]
                    for k in ("png", "stop", "length", "verbatim_train")
                ),
                "Exchange differs from opposite authentic-cue output",
            )
    return cases, pixels, roster


def build_cards(cases, pixels, roster, texts, readings, seed):
    wanted = {r["id"] for r in roster["panel"]}
    cards = []
    mapping = {}
    members = set()
    for c in cases:
        if c["id"] not in wanted:
            continue
        for q in c["examples"]:
            groups = defaultdict(list)
            for arm, f in q["arms"].items():
                groups[pixels[f["png"]]].append(arm)
            for surface, arms in groups.items():
                h, x = texts[c["id"], q["id"]]
                png = q["arms"][arms[0]]["png"]
                ident = masked.h(seed, c["id"], q["id"], png)
                cards.append(
                    dict(
                        id=ident,
                        headword=h,
                        head_png=c["head"],
                        example=x,
                        example_png=q["png"],
                        answer=a.readback(surface, readings),
                        answer_png=png,
                    )
                )
                mapping[ident] = dict(
                    head_id=c["id"], example_id=q["id"], arms=sorted(arms)
                )
                members.update((png, c["head"], q["png"]))
    a.require(
        len(cards) == len(mapping)
        and sum(len(x["arms"]) for x in mapping.values())
        == len(wanted) * 2 * len(ARMS),
        "Incomplete mask or duplicate card",
    )
    return sorted(cards, key=lambda c: c["id"]), mapping, members


def mask(gen, seal_sha):
    cases, pixels, roster = verify(gen, seal_sha)
    readings, texts = old.reading_sources(cases, pixels)
    ids = []
    for role in READERS:
        keys = PRIVATE / "keys"
        keys.mkdir(parents=True, exist_ok=True)
        path = keys / (role + ".seed")
        if not path.exists():
            with path.open("xb") as f:
                f.write(secrets.token_bytes(32))
            path.chmod(0o600)
        cards, mapping, members = build_cards(
            cases, pixels, roster, texts, readings, path.read_bytes()
        )
        folder = PRIVATE / role
        b = io.BytesIO()
        with ZipFile(gen / "pixels.zip") as orig, ZipFile(b, "w") as out:
            for name in sorted(members):
                out.writestr(ZipInfo(name + ".png"), orig.read(name + ".png"))
        a.save(folder / "images.zip", b.getvalue())
        packet = dict(
            cards=cards,
            rubric=old.RUBRIC,
            attribution=masked.LICENSE,
            images_sha256=a.hashfile(folder / "images.zip"),
        )
        a.save(folder / "packet.json", a.encode(packet))
        seal = a.hashfile(folder / "packet.json")
        a.save(
            keys / (role + ".json"),
            a.encode(dict(mapping=mapping, freeze=seal_sha, packet_sha256=seal)),
        )
        ids.append(set(mapping))
        print(role, seal, len(cards))
    a.require(not ids[0] & ids[1], "Reused reviewer card IDs")


def load_votes(role, ballot_sha, seal_sha, cases, pixels):
    root = PRIVATE / role
    key = a.read(PRIVATE / "keys" / (role + ".json"))
    old.pin(root / "packet.json", key["packet_sha256"])
    packet = a.read(root / "packet.json")
    old.pin(root / "images.zip", packet["images_sha256"])
    old.pin(root / "ballot.json", ballot_sha)
    b = a.read(root / "ballot.json")
    vs = {v["id"]: v for v in b["votes"]}
    a.require(
        b["reviewer"]
        and b["familiarity"]
        and b["packet_sha256"] == key["packet_sha256"]
        and key["freeze"] == seal_sha,
        "Wrong ballot or missing disclosure",
    )
    a.require(
        len(vs) == len(b["votes"]) == len(packet["cards"])
        and vs.keys() == key["mapping"].keys() == {c["id"] for c in packet["cards"]},
        "Missing, duplicate or unexpected vote",
    )
    byid = {(c["id"], q["id"]): (c, q) for c in cases for q in c["examples"]}
    out = {}
    for card in packet["cards"]:
        v = vs[card["id"]]
        old.check_vote(v, card)
        m = key["mapping"][card["id"]]
        c, q = byid[m["head_id"], m["example_id"]]
        a.require(
            card["head_png"] == c["head"] and card["example_png"] == q["png"],
            "Masked source mismatch",
        )
        for arm in m["arms"]:
            k = c["id"], q["id"], arm
            a.require(
                k not in out
                and pixels[q["arms"][arm]["png"]] == pixels[card["answer_png"]],
                "Masked answer mismatch",
            )
            out[k] = v
    return out


def summarize(panel, votes, seed=71239):
    flags = {}
    summary = {}
    joined = []
    for arm in ARMS:
        cnt = Counter()
        whole = []
        for c in panel:
            pair = []
            for q in c["examples"]:
                f = q["arms"][arm]
                v = votes[c["id"], q["id"], arm]
                visible = bool(f["length"]) and old.visible_whole(v)
                ok = visible and f["stop"] == "eos"
                pair.append(ok)
                cnt.update(
                    [
                        k + "_" + v[k]
                        for k in (
                            "specific",
                            "complete",
                            "grammatical",
                            "ambiguous",
                            "partial_cue",
                            "fidelity",
                            "unsupported",
                        )
                    ]
                )
                cnt["visible_whole"] += visible
                cnt["whole_train_verbatim"] += ok and f["verbatim_train"]
                cnt["whole_novel"] += ok and not f["verbatim_train"]
                joined.append(
                    dict(
                        head_id=c["id"],
                        example_id=q["id"],
                        arm=arm,
                        png=f["png"],
                        stop=f["stop"],
                        vote_id=v["id"],
                        visible_whole=visible,
                        whole=ok,
                        train=f["verbatim_train"],
                    )
                )
            whole.append(pair)
        flags[arm] = np.asarray(whole, dtype=bool)
        summary[arm] = dict(
            counts=cnt,
            whole=int(flags[arm].sum()),
            both=int(flags[arm].all(axis=1).sum()),
        )
    n = len(panel)
    draws = np.random.Generator(np.random.PCG64(seed)).integers(
        n, size=(10000, n), dtype=np.int32
    )
    contrasts = {}
    picks = {}
    pl = flags["true_cue"]
    for arm in ARMS[1:]:
        other = flags[arm]
        contrasts[arm] = a.paired(pl, other, draws) | dict(
            usage_gains=int((pl & ~other).sum()),
            usage_losses=int((~pl & other).sum()),
            usage_both=int((pl & other).sum()),
            usage_neither=int((~pl & ~other).sum()),
        )
        if arm in ("retrieval", "swapped_cue"):
            for i, c in enumerate(panel):
                for j, q in enumerate(c["examples"]):
                    for which, flag in (
                        ("gain", pl[i, j] and not other[i, j]),
                        ("loss", other[i, j] and not pl[i, j]),
                    ):
                        if flag:
                            picks.setdefault(
                                "first_" + which + "_vs_" + arm,
                                dict(head_id=c["id"], example_id=q["id"]),
                            )
    return dict(
        heads=n,
        arms=summary,
        paired=contrasts,
        specimens=picks,
        passed=all(
            contrasts[k]["usage_gains"] > contrasts[k]["usage_losses"] for k in TESTED
        ),
    ), joined


def exact(gen, seal_sha):
    rows, pixels, _ = verify(gen, seal_sha)
    ledger = []
    for c, s, r in zip(rows, data.dev_sources(), data.dev_refs(), strict=True):
        a.require(c["id"] == s["id"] == r["id"], "Attachment roster mismatch")
        pair = []
        for q, t in zip(c["examples"], r["targets"], strict=True):
            target = tuple(s["candidates"][t]["keys"])
            arms = {}
            for arm, f in q["arms"].items():
                seq = pixels[f["png"]]
                arms[arm] = dict(
                    png=f["png"],
                    stop=f["stop"],
                    length=len(seq),
                    train=f["verbatim_train"],
                    exact=bool(seq) and f["stop"] == "eos" and seq == target,
                )
            pair.append(dict(id=q["id"], target=t, arms=arms))
        ledger.append(dict(id=c["id"], examples=pair))
    measures = {}
    for arm in ARMS:
        fs = [q["arms"][arm] for r in ledger for q in r["examples"]]
        measures[arm] = dict(
            exact=sum(f["exact"] for f in fs),
            both_exact=sum(
                all(q["arms"][arm]["exact"] for q in r["examples"]) for r in ledger
            ),
            exact_novel=sum(f["exact"] and not f["train"] for f in fs),
            training_verbatim=sum(f["train"] for f in fs),
            blank=sum(f["length"] == 0 for f in fs),
            length=a.lengths([f["length"] for f in fs]),
            distinct_images=len({f["png"] for f in fs}),
            stops=dict(Counter(f["stop"] for f in fs)),
        )
    path = PUBLIC / "exact.jsonl.gz"
    a.save(
        path,
        gzip.compress(
            b"".join(
                (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()
                for v in ledger
            ),
            mtime=0,
        ),
    )
    a.save(
        PUBLIC / "exact.json",
        a.encode(
            dict(
                freeze=seal_sha,
                heads=len(rows),
                queries=2 * len(rows),
                archive_pngs=len(pixels),
                arms=measures,
                ledger_sha256=a.hashfile(path),
            )
        ),
    )


def specimens(gen, picks, panel, pixels):
    reading = data.readings()
    display = {
        r["id"]: (r["head_text"], {q["id"]: q["text"] for q in r["examples"]})
        for r in data.dev_sources()
    }
    byid = {c["id"]: c for c in panel}
    b = io.BytesIO()
    with ZipFile(gen / "pixels.zip") as inp, ZipFile(b, "w") as z:
        for name, selection in picks.items():
            c = byid[selection["head_id"]]
            head, texts = display[c["id"]]
            files = {"head": c["head"]}
            examples = []
            for j, q in enumerate(c["examples"]):
                files[f"usage_{j}"] = q["png"]
                examples.append(
                    dict(
                        id=q["id"],
                        text=texts[q["id"]],
                        reads={
                            k: a.readback(pixels[f["png"]], reading)
                            for k, f in q["arms"].items()
                        },
                    )
                )
                for arm, f in q["arms"].items():
                    files[f"usage_{j}_{arm}"] = f["png"]
            for f, h in files.items():
                z.writestr(ZipInfo(f"{name}/{f}.png"), inp.read(h + ".png"))
            z.writestr(
                ZipInfo(f"{name}/case.json"),
                a.encode(
                    dict(
                        selection=selection,
                        headword=head,
                        examples=examples,
                        original_png_sha256=files,
                    )
                ),
            )
    a.save(PUBLIC / "specimens.zip", b.getvalue())


def join(gen, seal_sha, primary_sha, secondary_sha):
    from scripts.score_classical_evidence import agreement

    rows, pixels, roster = verify(gen, seal_sha)
    want = {r["id"] for r in roster["panel"]}
    panel = [r for r in rows if r["id"] in want]
    a.require(len(panel) == 32, "Wrong reserved head count")
    results = {}
    ledgers = {}
    vmap = {}
    for role, h in zip(READERS, (primary_sha, secondary_sha), strict=True):
        vs = load_votes(role, h, seal_sha, rows, pixels)
        vmap[role] = vs
        a.require(len(vs) == 320, "Incomplete mapped panel")
        results[role], ledgers[role] = summarize(panel, vs)
        for f in ("packet.json", "images.zip", "ballot.json"):
            a.save(PUBLIC / "review" / role / f, (PRIVATE / role / f).read_bytes())
        a.save(
            PUBLIC / "review" / role / "mapping.json",
            (PRIVATE / "keys" / (role + ".json")).read_bytes(),
        )
        a.save(PUBLIC / "review" / role / "joined.json", a.encode(ledgers[role]))
    pr, se = (vmap[k] for k in READERS)
    distinct = {}
    for c in panel:
        for q in c["examples"]:
            for arm, f in q["arms"].items():
                distinct[c["id"], q["id"], pixels[f["png"]]] = (c["id"], q["id"], arm)
    kappas = {
        field: agreement([(pr[k][field], se[k][field]) for k in distinct.values()])
        for field in (
            "specific",
            "complete",
            "grammatical",
            "ambiguous",
            "partial_cue",
            "fidelity",
            "unsupported",
        )
    }
    kappas["visible_whole"] = agreement(
        [
            (old.visible_whole(pr[k]), old.visible_whole(se[k]))
            for k in distinct.values()
        ]
    )
    joint = {
        arm: sum(
            v["whole"] and w["whole"]
            for v, w in zip(ledgers["primary"], ledgers["secondary"], strict=True)
            if v["arm"] == arm
        )
        for arm in ARMS
    }
    specimens(gen, results["primary"]["specimens"], panel, pixels)
    paths = [p for p in PUBLIC.rglob("*") if p.is_file() and p.name != "result.json"]
    a.save(
        PUBLIC / "result.json",
        a.encode(
            dict(
                freeze_sha256=seal_sha,
                ballot_sha256=dict(primary=primary_sha, secondary=secondary_sha),
                readers=results,
                joint_whole=joint,
                agreement_unique_cards=kappas,
                passed=results["primary"]["passed"],
                files={str(p.relative_to(PUBLIC)): a.hashfile(p) for p in paths},
            )
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("mask", "exact", "join"))
    cli.add_argument("--freeze-sha256", required=True)
    cli.add_argument("--primary-sha256")
    cli.add_argument("--secondary-sha256")
    cli.add_argument("--release", type=Path, default=GEN)
    args = cli.parse_args()
    if args.stage == "join":
        if not args.primary_sha256 or not args.secondary_sha256:
            cli.error("Both sealed ballot hashes are required")
        join(
            args.release, args.freeze_sha256, args.primary_sha256, args.secondary_sha256
        )
    elif args.stage == "mask":
        mask(args.release, args.freeze_sha256)
    else:
        exact(args.release, args.freeze_sha256)
