"""Authenticate and assess free planner outputs on the reserved Kaikki DEV panel."""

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
from scripts import reserve_visual_usage_planner as reservation
from scripts import review_visual_usage as masked
from scripts.etym import prepare_kaikki_chinese_senses as data

PUBLIC = reservation.OUT
GEN = a.ROOT / "references/evidence/visual_usage_planner"
PRIVATE = a.ROOT / "artifacts/visual_usage_planner_assessment"
RESERVATION = "a01fde3b1af166f07444c3457c5cc614342d5cdc633626dfbf9a814f493d3b65"
ARMS = ("planned", "retrieval", "prior", "exchanged")
RUBRIC = (
    "Read one Chinese headword, one Chinese usage, and one anonymous English answer. "
    "Judge the sense of that headword in that usage. Ordinary standalone dictionary fragments can be grammatical. "
    "A true single-word definition may suffice. Generic, vague, or merely associated keywords do not suffice. "
    "A plausible fragment with additional irrelevant assertions fails the whole gloss. "
    "Give each card id, sense_zh (your own Chinese sense), cue (an exact contiguous string from the usage, "
    "empty if no decisive cue), fidelity (supported/possible/incompatible/unreadable), "
    "specific (yes/no), complete (yes/no), grammatical (yes/no), unsupported (yes/no/indeterminate), "
    "partial_cue (yes/no; at least one meaningful word fits some part of the target sense), "
    "ambiguous (yes/no; the Chinese source admits multiple interpretations), and a case-specific reason. "
    "Rate all visible ink, including any unrelated continuation. Read homographic printed Latin letters in "
    "English context; alternatives in double brackets transcribe one printed cell. "
    "Return JSON {reviewer, familiarity, packet_sha256, votes:[...]}, one vote per card. "
    "Do not consult attached senses, other examples, model traces or mappings."
)


def pin(path, sha):
    a.require(
        a.DIGEST.fullmatch(sha) and a.hashfile(path) == sha,
        f"Binding mismatch at {path}",
    )


def verify(gen, seal_sha):
    pin(PUBLIC / "reservation.json", RESERVATION)
    roster = a.read(PUBLIC / "reservation.json")
    pin(PUBLIC / "inputs.json", roster["inputs_sha256"])
    pin(gen / "freeze.json", seal_sha)
    seal = a.read(gen / "freeze.json")
    for name in ("emissions.json", "pixels.zip"):
        pin(gen / name, seal["files"][name])
    for path, digest in seal["bindings"].items():
        pin(a.ROOT / path, digest)
    pin(data.RECEIPT, roster["preparation_sha256"])
    pin(a.GEN / "freeze.json", roster["old_freeze"])
    prior_seal = a.read(a.GEN / "freeze.json")
    pin(a.GEN / "emissions.json", prior_seal["files"]["emissions.json"])
    pin(a.GEN / "pixels.zip", prior_seal["files"]["pixels.zip"])
    old = a.read(a.GEN / "emissions.json")["cases"]
    pixels = a.read_pixels(gen / "pixels.zip")
    manifest = a.read(gen / "emissions.json")
    rows = manifest["cases"]
    a.require(
        manifest["pngs"] == len(pixels) and seal["heads"] == roster["heads"],
        "Incomplete frozen image or head inventory",
    )
    source = a.read(PUBLIC / "inputs.json")["cases"]
    a.require(
        len(rows) == len(old) == len(source) == roster["heads"] == 204,
        "Incomplete DEV roster",
    )
    observed = {
        pixels[f["png"]]
        for r in rows
        for q in r["examples"]
        for f in q["arms"].values()
    }
    seen = set()
    for r in data.train():
        seq = tuple(r["gloss"])
        if seq in observed:
            seen.add(seq)
    for c, s, o in zip(rows, source, old, strict=True):
        a.require(
            c["id"] == s["id"] == o["id"]
            and c["head"] == s["head"] == o["head"]
            and c["head"] in pixels,
            "Incorrect head or source order",
        )
        a.require(len(c["examples"]) == 2, "Missing second usage")
        for i, (q, src, prev) in enumerate(
            zip(c["examples"], s["examples"], o["examples"], strict=True)
        ):
            a.require(
                q["png"] == src["png"] == prev["png"]
                and q["png"] in pixels
                and q["id"] == src["id"] == prev["id"],
                "Changed usage",
            )
            arms = q["arms"]
            a.require(set(arms) == set(ARMS), "Unexpected arms")
            for arm, f in arms.items():
                seq = pixels[f["png"]]
                a.require(
                    f["length"] == len(seq) and f["verbatim_train"] == (seq in seen),
                    "Length or training membership mismatch",
                )
                a.require(
                    f["stop"] in (("eos", "cap") if arm == "prior" else ("eos",)),
                    "Unexpected termination status",
                )
            prior = prev["free"]["conditioned"]
            a.require(
                all(arms["prior"][k] == prior[k] for k in ("png", "stop", "length")),
                "Changed frozen prior",
            )
            donor = c["examples"][1 - i]["arms"]["planned"]
            a.require(
                arms["exchanged"]["donor_id"] == c["examples"][1 - i]["id"],
                "Wrong exchanged usage ID",
            )
            for arm in ("planned", "exchanged"):
                f = arms[arm]
                seq = pixels[f["png"]]
                begin, end = f["prefix_tiles"], len(seq) - f["suffix_tiles"]
                a.require(
                    0 <= begin <= end <= len(seq)
                    and seq[begin:end] == tuple(f["anchor"]),
                    "Emitted word differs from traced frame interval",
                )
            a.require(
                all(
                    arms["exchanged"][k] == donor[k]
                    for k in ("png", "stop", "length", "verbatim_train")
                ),
                "Source exchange differs from independently emitted opposite usage",
            )
            a.require(
                arms["retrieval"]["verbatim_train"],
                "Retrieval outside complete TRAIN glosses",
            )
    return rows, pixels, roster


def reading_sources(rows, pixels):
    # This join adds accurate display strings after inference. No attachment is needed.
    readings = data.readings()
    out = {}
    for c, s in zip(rows, data.dev_sources(), strict=True):
        a.require(c["id"] == s["id"], "Display roster changed")
        a.verify_text(s["head_text"], pixels[c["head"]], readings)
        for q, example in zip(c["examples"], s["examples"], strict=True):
            a.verify_text(example["text"], pixels[q["png"]], readings)
            out[c["id"], q["id"]] = (s["head_text"], example["text"])
    return readings, out


def make_packet(rows, pixels, roster, readings, texts, seed):
    ids = {v["id"] for v in roster["panel"]}
    cards = []
    key = {}
    imgs = set()
    for c in rows:
        if c["id"] not in ids:
            continue
        for q in c["examples"]:
            head, text = texts[c["id"], q["id"]]
            groups = defaultdict(list)
            for name, f in q["arms"].items():
                groups[pixels[f["png"]]].append(name)
            for seq, names in groups.items():
                png = q["arms"][names[0]]["png"]
                ident = masked.h(seed, c["id"], q["id"], png)
                cards.append(
                    dict(
                        id=ident,
                        headword=head,
                        example=text,
                        head_png=c["head"],
                        example_png=q["png"],
                        answer=a.readback(seq, readings),
                        answer_png=png,
                    )
                )
                key[ident] = dict(
                    head_id=c["id"], example_id=q["id"], arms=sorted(names)
                )
                imgs.update((c["head"], q["png"], png))
    a.require(
        len(key) == len(cards)
        and sum(len(m["arms"]) for m in key.values()) == len(ids) * 2 * len(ARMS),
        "Incomplete masking",
    )
    return sorted(cards, key=lambda v: v["id"]), key, imgs


def mask(gen, seal_sha):
    rows, pixels, roster = verify(gen, seal_sha)
    readings, texts = reading_sources(rows, pixels)
    priv = PRIVATE / "keys"
    priv.mkdir(parents=True, exist_ok=True)
    seed = priv / "mask.seed"
    if not seed.exists():
        with seed.open("xb") as f:
            f.write(secrets.token_bytes(32))
        seed.chmod(0o600)
    cards, mapping, images = make_packet(
        rows, pixels, roster, readings, texts, seed.read_bytes()
    )
    packet = PRIVATE / "reader"
    b = io.BytesIO()
    with ZipFile(gen / "pixels.zip") as original, ZipFile(b, "w") as dest:
        for h in sorted(images):
            dest.writestr(ZipInfo(h + ".png"), original.read(h + ".png"))
    a.save(packet / "images.zip", b.getvalue())
    a.save(
        packet / "packet.json",
        a.encode(
            dict(
                cards=cards,
                rubric=RUBRIC,
                attribution=masked.LICENSE,
                images_sha256=a.hashfile(packet / "images.zip"),
            )
        ),
    )
    psha = a.hashfile(packet / "packet.json")
    a.save(
        priv / "mapping.json",
        a.encode(dict(freeze=seal_sha, packet_sha256=psha, mapping=mapping)),
    )
    print(psha, len(cards))


def check_vote(v, c):
    a.require(
        v["sense_zh"].strip() and v["reason"].strip() and v["cue"] in c["example"],
        "Missing sense or cue: " + c["id"],
    )
    a.require(
        v["fidelity"] in masked.RATINGS
        and v["unsupported"] in ("yes", "no", "indeterminate"),
        "Unrecognized judgment",
    )
    a.require(
        all(
            v[k] in ("yes", "no")
            for k in ("specific", "complete", "grammatical", "partial_cue", "ambiguous")
        ),
        "Unrecognized binary judgment",
    )


def visible_whole(v):
    return (
        v["fidelity"] == "supported"
        and all(v[k] == "yes" for k in ("specific", "complete", "grammatical"))
        and v["unsupported"] == "no"
    )


def ballot(rows, pixels, sha, seal_sha):
    root = PRIVATE / "reader"
    key = a.read(PRIVATE / "keys/mapping.json")
    packet = a.read(root / "packet.json")
    pin(root / "packet.json", key["packet_sha256"])
    pin(root / "images.zip", packet["images_sha256"])
    pin(root / "ballot.json", sha)
    b = a.read(root / "ballot.json")
    a.require(
        key["freeze"] == seal_sha
        and b["packet_sha256"] == key["packet_sha256"]
        and b["reviewer"]
        and b["familiarity"],
        "Ballot binding or reviewer missing",
    )
    vs = {v["id"]: v for v in b["votes"]}
    a.require(
        len(vs) == len(b["votes"]) == len(packet["cards"])
        and vs.keys() == key["mapping"].keys() == {c["id"] for c in packet["cards"]},
        "Missing or duplicate votes",
    )
    by_id = {(r["id"], q["id"]): (r, q) for r in rows for q in r["examples"]}
    joined = {}
    for card in packet["cards"]:
        ident = card["id"]
        v = vs[ident]
        check_vote(v, card)
        k = key["mapping"][ident]
        c, q = by_id[k["head_id"], k["example_id"]]
        a.require(
            card["head_png"] == c["head"] and card["example_png"] == q["png"],
            "Changed masked source",
        )
        for arm in k["arms"]:
            a.require(
                pixels[q["arms"][arm]["png"]] == pixels[card["answer_png"]],
                "Changed masked reply",
            )
            ij = (c["id"], q["id"], arm)
            a.require(ij not in joined, "Duplicate mapped arm")
            joined[ij] = v
    return joined


def score_semantics(rows, judged, roster):
    heads = {r["id"] for r in roster["panel"]}
    panel = [c for c in rows if c["id"] in heads]
    a.require(
        len(panel) == len(heads) == 24 and len(judged) == 24 * 2 * len(ARMS),
        "Fixed cohort differs",
    )
    entries = []
    stats = {}
    flags = {}
    for arm in ARMS:
        decisions = []
        cnt = Counter()
        for c in panel:
            row = []
            for q in c["examples"]:
                f = q["arms"][arm]
                v = judged[c["id"], q["id"], arm]
                vis = bool(f["length"]) and visible_whole(v)
                whole = vis and finished(f)
                row.append(whole)
                for name in (
                    "fidelity",
                    "specific",
                    "complete",
                    "grammatical",
                    "partial_cue",
                    "ambiguous",
                    "unsupported",
                ):
                    cnt[name + "_" + v[name]] += 1
                cnt["visible_whole"] += vis
                entries.append(
                    dict(
                        head_id=c["id"],
                        example_id=q["id"],
                        arm=arm,
                        png=f["png"],
                        stop=f["stop"],
                        vote_id=v["id"],
                        visible=vis,
                        whole=whole,
                    )
                )
            decisions.append(row)
        flags[arm] = np.array(decisions, dtype=bool)
        stats[arm] = dict(
            both=int(flags[arm].all(axis=1).sum()),
            whole=int(flags[arm].sum()),
            counts=dict(cnt),
        )
    draws = np.random.Generator(np.random.PCG64(80523)).integers(
        len(panel), size=(10000, len(panel)), dtype=np.int32
    )
    contrasts = {}
    for arm in ARMS[1:]:
        pl, co = flags["planned"], flags[arm]
        contrasts[arm] = a.paired(pl, co, draws) | dict(
            usage_gains=int((pl & ~co).sum()),
            usage_losses=int((co & ~pl).sum()),
            usage_both=int((pl & co).sum()),
            usage_neither=int((~pl & ~co).sum()),
        )
    picks = {}
    for c, pl, ret in zip(panel, flags["planned"], flags["retrieval"], strict=True):
        for mode, ok in (
            ("first_credited_pair", all(pl)),
            ("first_failed_pair", not all(pl)),
        ):
            if ok:
                picks.setdefault(mode, dict(head_id=c["id"]))
        for j, q in enumerate(c["examples"]):
            for mode, ok in (
                ("first_gain_over_retrieval", pl[j] and not ret[j]),
                ("first_loss_to_retrieval", ret[j] and not pl[j]),
            ):
                if ok:
                    picks.setdefault(mode, dict(head_id=c["id"], example_id=q["id"]))
    return dict(
        heads=len(panel),
        arms=stats,
        paired=contrasts,
        specimens=picks,
        passed=all(v["usage_gains"] > v["usage_losses"] for v in contrasts.values()),
    ), entries


def finished(f):
    return f["stop"] == "eos"


def exact(rows, pixels):
    out = []
    for c, s, r in zip(rows, data.dev_sources(), data.dev_refs(), strict=True):
        a.require(c["id"] == s["id"] == r["id"], "Reference order differs")
        pair = []
        for i, q in enumerate(c["examples"]):
            target = tuple(s["candidates"][r["targets"][i]]["keys"])
            measures = {}
            for arm, f in q["arms"].items():
                seq = pixels[f["png"]]
                words = sum(
                    k != a.SPACE and (j == 0 or seq[j - 1] == a.SPACE)
                    for j, k in enumerate(seq)
                )
                measures[arm] = dict(
                    exact=bool(seq) and finished(f) and seq == target,
                    finished=finished(f),
                    stop=f["stop"],
                    length=len(seq),
                    words=words,
                    train=f["verbatim_train"],
                    png=f["png"],
                )
            pair.append(dict(id=q["id"], target=r["targets"][i], arms=measures))
        out.append(dict(id=c["id"], examples=pair))
    counts = {}
    for arm in ARMS:
        fs = [e["arms"][arm] for c in out for e in c["examples"]]
        counts[arm] = dict(
            queries=len(fs),
            exact=sum(f["exact"] for f in fs),
            both_exact=sum(
                all(e["arms"][arm]["exact"] for e in c["examples"]) for c in out
            ),
            blanks=sum(f["length"] == 0 for f in fs),
            stops=dict(Counter(f["stop"] for f in fs)),
            single_word=sum(f["words"] == 1 for f in fs),
            lengths=a.lengths([f["length"] for f in fs]),
            train_gloss=sum(f["train"] for f in fs),
            distinct_reply_images=len({f["png"] for f in fs}),
        )
    return counts, out


def save_examples(gen, picks, rows, pixels):
    readings, texts = reading_sources(rows, pixels)
    byid = {r["id"]: r for r in rows}
    b = io.BytesIO()
    with ZipFile(gen / "pixels.zip") as orig, ZipFile(b, "w") as z:
        for kind, k in picks.items():
            c = byid[k["head_id"]]
            files = {"head": c["head"]}
            e_rows = []
            for i, q in enumerate(c["examples"]):
                files[f"example_{i}"] = q["png"]
                h, x = texts[c["id"], q["id"]]
                for arm, f in q["arms"].items():
                    files[f"example_{i}_{arm}"] = f["png"]
                e_rows.append(
                    dict(
                        id=q["id"],
                        usage=x,
                        answers={
                            arm: a.readback(pixels[f["png"]], readings)
                            for arm, f in q["arms"].items()
                        },
                    )
                )
            for name, d in files.items():
                z.writestr(ZipInfo(kind + "/" + name + ".png"), orig.read(d + ".png"))
            z.writestr(
                ZipInfo(kind + "/case.json"),
                a.encode(dict(selection=k, headword=h, examples=e_rows, files=files)),
            )
    a.save(PUBLIC / "specimens.zip", b.getvalue())


def score(gen, seal_sha):
    rows, pixels, _ = verify(gen, seal_sha)
    counts, ledger = exact(rows, pixels)
    a.save(
        PUBLIC / "exact.jsonl.gz",
        gzip.compress(
            b"".join(
                (json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode()
                for r in ledger
            ),
            mtime=0,
        ),
    )
    a.save(
        PUBLIC / "exact.json",
        a.encode(
            dict(
                freeze=seal_sha,
                native_pngs=len(pixels),
                heads=len(rows),
                arms=counts,
                ledger_sha256=a.hashfile(PUBLIC / "exact.jsonl.gz"),
            )
        ),
    )


def join(gen, seal_sha, vote_sha):
    rows, pixels, roster = verify(gen, seal_sha)
    vs = ballot(rows, pixels, vote_sha, seal_sha)
    result, entries = score_semantics(rows, vs, roster)
    save_examples(gen, result["specimens"], rows, pixels)
    for f in ("packet.json", "images.zip", "ballot.json"):
        a.save(PUBLIC / "review" / f, (PRIVATE / "reader" / f).read_bytes())
    a.save(PUBLIC / "review/mapping.json", (PRIVATE / "keys/mapping.json").read_bytes())
    a.save(PUBLIC / "review/joined.json", a.encode(entries))
    digests = {
        str(p.relative_to(PUBLIC)): a.hashfile(p)
        for p in PUBLIC.rglob("*")
        if p.is_file() and p.name != "result.json"
    }
    a.save(
        PUBLIC / "result.json",
        a.encode(dict(result, freeze=seal_sha, ballot_sha256=vote_sha, files=digests)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("mask", "score", "join"))
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--vote-sha256")
    p.add_argument("--release", type=Path, default=GEN)
    args = p.parse_args()
    if args.stage == "join":
        if not args.vote_sha256:
            p.error("--vote-sha256 is required")
        join(args.release, args.freeze_sha256, args.vote_sha256)
    elif args.stage == "score":
        score(args.release, args.freeze_sha256)
    else:
        mask(args.release, args.freeze_sha256)
