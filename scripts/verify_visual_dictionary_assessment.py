"""Recount the finished DEV comparison from original definition pixels and independently sealed ballots."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "references/evidence"
PUBLIC = BASE / "visual_dictionary_assessment"
FROZEN = BASE / "visual_dictionary_writer"
ORIGINAL = BASE / "visual_usage_writer"
ORIGINAL_SHA = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
OLD_JOIN = BASE / "visual_cue_assessment/exact.jsonl.gz"
OLD_SHA = "9848a8559dd9bd9261c433a51be32fbb54a240621e5bdcad3306b354921e9a20"
ARMS = ("broad", "repeated", "retrieval", "prior", "exchanged")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path, expected=None):
    raw = path.read_bytes()
    if expected:
        check(digest(raw) == expected, f"Digest mismatch at {path}")
    return json.loads(raw)


def ledger(path, expected):
    raw = path.read_bytes()
    check(digest(raw) == expected, f"Ledger digest mismatch at {path}")
    return list(map(json.loads, gzip.decompress(raw).splitlines()))


def pixels(path, expected):
    raw = path.read_bytes()
    check(digest(raw) == expected, f"Archive digest mismatch at {path}")
    images = {}
    with ZipFile(io.BytesIO(raw)) as archive:
        for item in archive.infolist():
            content = archive.read(item)
            addr = digest(content)
            check(item.filename == addr + ".png" and addr not in images, "Image address or uniqueness")
            with Image.open(io.BytesIO(content)) as im:
                check(im.format == "PNG" and im.mode == "L" and im.height == 32, "Invalid native strip")
                check(
                    im.width % 32 == 0 or (im.width == 1 and im.getextrema() == (255, 255)),
                    "Invalid strip width or blank",
                )
                images[addr] = (im.size, im.tobytes())
    return images


def check_exact(freeze_sha):
    receipt = load(PUBLIC / "exact.json")
    check(receipt["freeze"] == freeze_sha, "Exact ledger bound to wrong generation")
    rows = ledger(PUBLIC / "exact.jsonl.gz", receipt["ledger_sha256"])
    old_rows = ledger(OLD_JOIN, OLD_SHA)
    generation = load(FROZEN / "freeze.json", freeze_sha)["files"]
    previous = load(ORIGINAL / "freeze.json", ORIGINAL_SHA)["files"]
    src = load(ORIGINAL / "emissions.json", previous["emissions.json"])["cases"]
    produced = load(FROZEN / "emissions.json", generation["emissions.json"])["cases"]
    original = pixels(ORIGINAL / "pixels.zip", previous["pixels.zip"])
    answers = pixels(FROZEN / "pixels.zip", generation["pixels.zip"])
    check(len(rows) == 204 and len({r["id"] for r in rows}) == 204, "Invalid DEV cohort")
    totals, double, stops = Counter(), Counter(), Counter()
    for r, prev, c, emit in zip(rows, old_rows, src, produced, strict=True):
        check(
            r["id"] == prev["id"] == c["id"] == emit["id"] and c["head"] == emit["head"],
            "Head mismatch",
        )
        counts = Counter()
        check(sorted(q["target"] for q in prev["examples"]) == [0, 1], "Wrong original attachments")
        for q, op, qp, eq in zip(
            r["examples"], prev["examples"], c["examples"], emit["examples"], strict=True
        ):
            check(
                q["id"] == op["id"] == qp["id"] == eq["id"]
                and qp["png"] == eq["png"]
                and q["target"] == op["target"],
                "Usage mismatch",
            )
            target = original[c["candidates"][op["target"]]["png"]]
            for arm in ARMS:
                f, scored = eq["arms"][arm], q["arms"][arm]
                view = answers[f["png"]]
                exact = view == target and f["stop"] == "eos" and view[0][0] > 1
                check(
                    all(f[k] == scored[k] for k in ("length", "stop", "png"))
                    and f["length"] == view[0][0] // 32
                    and scored["exact"] == exact,
                    "Exact decision mismatch",
                )
                totals[arm] += exact
                counts[arm] += exact
                stops[arm, f["stop"]] += 1
        double.update({k: n == 2 for k, n in counts.items()})
    for arm, stats in receipt["arms"].items():
        check(
            stats["exact"] == totals[arm]
            and stats["both_exact"] == double[arm]
            and stats["stops"] == {s: n for (a, s), n in stops.items() if a == arm},
            "Exact summary mismatch",
        )
    return produced, answers, dict(totals)


def visible(v):
    return (
        v["fidelity"] == "supported"
        and (v["specific"], v["grammatical"], v["complete"]) == ("yes", "yes", "yes")
        and v["unsupported"] == "no"
    )


def verify_ballot(role, sha, panel, images, result, seal):
    folder = PUBLIC / "review" / role
    ballot = load(folder / "ballot.json", sha)
    packet = load(folder / "packet.json", ballot["packet_sha256"])
    sent = pixels(folder / "images.zip", packet["images_sha256"])
    key = load(folder / "mapping.json")
    check(
        key["freeze"] == seal and key["packet_sha256"] == ballot["packet_sha256"],
        "Masked packet binding mismatch",
    )
    votes = {v["id"]: v for v in ballot["votes"]}
    identity = {}
    for c in panel:
        for q in c["examples"]:
            for name, f in q["arms"].items():
                identity.setdefault((c["head"], q["png"], images[f["png"]]), []).append(
                    (c["id"], q["id"], name, f)
                )
    check(
        len(votes) == len(ballot["votes"]) == len(packet["cards"]) == len(identity)
        and set(votes) == {c["id"] for c in packet["cards"]},
        "Incomplete deduplication or ballot",
    )
    check(set(votes) == set(key["mapping"]), "Wrong set of key addresses")
    seen, decisions, card_ids = {}, {}, {}
    for card in packet["cards"]:
        ident = card["id"]
        for field in ("head_png", "example_png", "answer_png"):
            h = card[field]
            check(sent[h] == images[h], "Changed masked image")
        addr = (card["head_png"], card["example_png"], sent[card["answer_png"]])
        check(addr not in seen and addr in identity, "Masked source and answer mismatch")
        credit = visible(votes[ident]) and addr[-1][0][0] > 1
        seen[addr] = credit
        m = key["mapping"][ident]
        items = identity[addr]
        check(
            sorted(m["arms"]) == sorted(arm for _, _, arm, _ in items),
            "Incorrect duplicate-to-arm mapping",
        )
        for hid, qid, arm, f in items:
            check(m["head_id"] == hid and m["example_id"] == qid, "Opaque identity mismatch")
            decisions[hid, qid, arm] = credit and f["stop"] == "eos"
            card_ids[hid, qid, arm] = ident
    joined = load(folder / "joined.json")
    check(
        len(joined) == len(decisions) == 320
        and len({(r["head_id"], r["example_id"], r["arm"]) for r in joined}) == 320,
        "Incomplete restored arm panel",
    )
    for r in joined:
        k = r["head_id"], r["example_id"], r["arm"]
        check(
            r["whole"] == decisions[k] and r["vote_id"] == card_ids[k],
            "Joined vote or whole-credit mismatch",
        )
    flags = {
        arm: np.asarray([[decisions[c["id"], q["id"], arm] for q in c["examples"]] for c in panel])
        for arm in ARMS
    }
    for arm, flags_arm in flags.items():
        score = result["arms"][arm]
        check(
            score["whole"] == flags_arm.sum() and score["both"] == flags_arm.all(1).sum(),
            "Arm score mismatch",
        )
    draws = np.random.Generator(np.random.PCG64(71239)).integers(32, size=(10000, 32), dtype=np.int32)
    for arm in ARMS[1:]:
        paired = result["paired"][arm]
        a, b = flags["broad"], flags[arm]
        if arm in ("repeated", "retrieval"):
            for label, mask in (("gain", a & ~b), ("loss", b & ~a)):
                first = next(
                    (
                        {"head_id": c["id"], "example_id": q["id"]}
                        for i, c in enumerate(panel)
                        for j, q in enumerate(c["examples"])
                        if mask[i, j]
                    ),
                    None,
                )
                check(
                    result["specimens"][f"first_{label}_vs_{arm}"] == first, "Specimen order mismatch"
                )
        for prefix, left, right in (("usage_", a, b), ("", a.all(1), b.all(1))):
            expected = (
                (left & ~right).sum(),
                (~left & right).sum(),
                (left & right).sum(),
                (~left & ~right).sum(),
            )
            check(
                tuple(paired[prefix + k] for k in ("gains", "losses", "both", "neither")) == expected,
                "Paired table mismatch",
            )
        for endpoint, dif in (
            ("both_rate", a.all(1).astype(int) - b.all(1)),
            ("individual_rate", (a.astype(int) - b).sum(1) / 2),
        ):
            stats = paired[endpoint]
            ci = np.percentile(dif[draws].sum(1) / 32, (2.5, 97.5))
            np.testing.assert_allclose(
                [stats["mean"], *stats["ci95"]], [sum(dif) / 32, *ci], atol=1e-12, rtol=0
            )
    passed = all(flags["broad"].sum() > flags[k].sum() for k in ("repeated", "retrieval", "exchanged"))
    check(result["passed"] == passed, "Development decision mismatch")
    return seen, set(votes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "secondary", "freeze"):
        p.add_argument("--" + name + "-sha256", required=True)
    args = p.parse_args()
    r = load(PUBLIC / "result.json")
    check(r["freeze"] == args.freeze_sha256, "Wrong joined result")
    for name, expected in r["files"].items():
        check(digest((PUBLIC / name).read_bytes()) == expected, f"Result binding mismatch for {name}")
    cases, imgs, exact = check_exact(args.freeze_sha256)
    ids = {c["id"] for c in load(PUBLIC / "reservation.json")["panel"]}
    panel = [c for c in cases if c["id"] in ids]
    check(len(panel) == 32, "Panel size mismatch")
    ballots = {"primary": args.primary_sha256, "secondary": args.secondary_sha256}
    check(r["ballots"] == ballots, "Ballot SHA mismatch")
    pr, se = [
        verify_ballot(role, sha, panel, imgs, r["readers"][role], r["freeze"])
        for role, sha in ballots.items()
    ]
    check(
        pr[0].keys() == se[0].keys() and pr[1].isdisjoint(se[1]),
        "Original cards or opaque IDs differ across reviewers",
    )
    n = len(pr[0])
    table = Counter((v, se[0][k]) for k, v in pr[0].items())
    matches = table[True, True] + table[False, False]
    first, second = sum(pr[0].values()), sum(se[0].values())
    expected = Fraction(first * second + (n - first) * (n - second), n * n)
    kappa = float((Fraction(matches, n) - expected) / (1 - expected)) if expected != 1 else None
    rating = r["agreement_unique_cards"]["visible_whole"]
    check((n, matches, kappa) == (rating["n"], rating["equal"], rating["kappa"]), "Agreement differs")
    with ZipFile(PUBLIC / "specimens.zip") as z, ZipFile(FROZEN / "pixels.zip") as original:
        check(set(z.namelist()) == set(r["specimen_pngs"]), "Wrong specimen members")
        for name, h in r["specimen_pngs"].items():
            check(z.read(name) == original.read(h + ".png"), "Changed specimen PNG")
    out = {
        "freeze": r["freeze"],
        "result_sha256": digest((PUBLIC / "result.json").read_bytes()),
        "ballots": ballots,
        "prior_attached_definition_freeze": ORIGINAL_SHA,
        "prior_attachment_ledger": OLD_SHA,
        "native_answer_reference_comparisons": len(cases) * 2 * len(ARMS),
        "exact": exact,
        "both_mapped_instances": 2 * len(panel) * 2 * len(ARMS),
        "cards_per_reviewer": n,
        "whole_agreement_counts": {
            "yes_yes": table[True, True],
            "yes_no": table[True, False],
            "no_yes": table[False, True],
            "no_no": table[False, False],
        },
        "verified_bootstrap_head_draws": 10000,
        "verified_specimen_png_instances": len(r["specimen_pngs"]),
        "primary_gate": r["passed"],
        "verifier_sha256": digest(Path(__file__).read_bytes()),
    }
    # This receipt binds the joined result. Keep it outside the directory whose
    # contents the original scorer binds on replay.
    receipt = BASE / "visual_dictionary_assessment_recount.json"
    serialized = (json.dumps(out, indent=2, sort_keys=True) + "\n").encode()
    if receipt.exists():
        check(receipt.read_bytes() == serialized, "Independent recount changed")
    else:
        with receipt.open("xb") as stream:
            stream.write(serialized)


if __name__ == "__main__":
    main()
