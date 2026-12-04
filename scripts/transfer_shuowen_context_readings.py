"""Transfer sealed lexical judgments only where both input and answer bytes match."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from scripts.assess_shuowen_context import (
    MODES,
    NATIVE,
    OLD_PIN,
    OUT as ASSESSED,
    PREVIOUS,
    REVIEW,
    ROLES,
    SPLITS,
    entries,
    pin,
)
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym.shuowen_seal_gloss_data import verify_release
from scripts.reserve_shuowen_context import sha
from scripts.score_visual_derivative import zipped_rows

PHYSICAL = NATIVE.with_name("shuowen_physical_escape")
DEST = NATIVE.with_name("shuowen_physical_transfer")
NATIVE_PIN = "6f81ace255cc2816d432b3b8028d2a4fb7d9c9a5aae14f94851f55f1aba10b45"
ASSESSMENT_PIN = "98b1fb8d59dc80c97a8ae94b5f075b619612208cca1d198e34ac1cdd2f4226bf"


def fetch(z, address, extension):
    if address is None:
        return None
    image = z.read(address + extension)
    require(sha(image) == address, "Content address mismatch")
    return image


def run(physical_pin):
    required = {
        s + "." + suffix
        for s in SPLITS
        for suffix in ("emissions.jsonl.gz", "pixels.zip")
    }
    verify_release(
        PHYSICAL / "freeze.json",
        physical_pin,
        required | {"cost.json"},
        [
            (NATIVE / "freeze.json").resolve(),
            Path("models/shuowen_physical_escape/fit.json").resolve(),
        ],
    )
    verify_release(NATIVE / "freeze.json", NATIVE_PIN, required, [])
    verify_release(PREVIOUS / "freeze.json", OLD_PIN, required, [])
    require(
        pin(ASSESSED / "result.json") == ASSESSMENT_PIN,
        "Changed original grade receipt",
    )
    old_grade = read(ASSESSED / "result.json")
    for name, expected in old_grade["files"].items():
        require(pin(ASSESSED / name) == expected, "Original evidence changed")
    grades = entries(ASSESSED / "judgments.jsonl.gz")
    panel = read(ASSESSED / "reservation.json")["free_panel"]
    votes = {
        role: {v["id"]: v for v in read(ASSESSED / (role + ".ballot.json"))["votes"]}
        for role in ROLES
    }
    matches = {}
    records = {}
    checks = []
    for split in SPLITS:
        a = entries(NATIVE / (split + ".emissions.jsonl.gz"))
        b = entries(PHYSICAL / (split + ".emissions.jsonl.gz"))
        archive = {
            r["id"]: r for r in entries(PREVIOUS / (split + ".emissions.jsonl.gz"))
        }
        with ZipFile(NATIVE / (split + ".pixels.zip")) as before, ZipFile(
            PHYSICAL / (split + ".pixels.zip")
        ) as after, ZipFile(PREVIOUS / (split + ".pixels.zip")) as old_zip:
            for old, new in zip(a, b, strict=True):
                sid = old["id"]
                require(
                    all(old[k] == new[k] for k in ("id", "group", "split", "ordinal")),
                    "Cohorts differ",
                )
                require(
                    old["split"] == split
                    and set(old["arms"]) == set(new["arms"]) == set(MODES),
                    "Wrong cohort or conditions",
                )
                same_inputs = {
                    k: fetch(before, old[k], ext) == fetch(after, new[k], ext)
                    for k, ext in (
                        ("source", ".jpg"),
                        ("context", ".png"),
                        ("donor_context", ".png"),
                    )
                }
                for mode in MODES:
                    o, v = old["arms"][mode], new["arms"][mode]
                    stable = {
                        "recipient": same_inputs["source"],
                        "quote": same_inputs["context"],
                        "intervention": mode != "exchanged"
                        or (
                            old["donor_id"] == new["donor_id"]
                            and same_inputs["donor_context"]
                        ),
                        "answer_bytes": fetch(before, o["png"], ".png")
                        == fetch(after, v["png"], ".png"),
                        "text": o["gloss"] == v["gloss"],
                        "body": o["body_keys"] == v["body_keys"],
                        "stop": o["stop"] == v["stop"],
                    }
                    matches[sid, mode] = all(stable.values())
                    records[sid, mode] = dict(
                        source=old["source"],
                        context=old["context"],
                        group=old["group"],
                        old_png=o["png"],
                        new_png=v["png"],
                        old_stop=o["stop"],
                        new_stop=v["stop"],
                        old_gloss=o["gloss"],
                        new_gloss=v["gloss"],
                    )
                    checks.append(
                        dict(
                            id=sid,
                            split=split,
                            mode=mode,
                            same=matches[sid, mode],
                            **stable,
                            **records[sid, mode],
                        )
                    )
                if sid in panel[split]:
                    fixed = archive[sid]
                    o = fixed["arms"]["radical"]
                    require(
                        fixed["source"] == old["source"]
                        and fixed["group"] == old["group"]
                        and fetch(old_zip, fixed["source"], ".jpg")
                        == fetch(before, old["source"], ".jpg"),
                        "Archived source differs",
                    )
                    raw = fetch(old_zip, o["png"], ".png")
                    require(o["png"] is None or raw, "Missing archived actual answer")
                    records[sid, "archived"] = dict(
                        source=old["source"],
                        context=old["context"],
                        group=old["group"],
                        old_png=o["png"],
                        new_png=o["png"],
                        old_stop=o["stop"],
                        new_stop=o["stop"],
                        old_gloss=o["gloss"],
                        new_gloss=o["gloss"],
                    )
                    matches[sid, "archived"] = (
                        same_inputs["source"] and same_inputs["context"]
                    )
    ledger = []
    seen = set()
    outcome = defaultdict(Counter)
    for v in grades:
        sid, arm, split, role = (v[k] for k in ("id", "arm", "split", "reviewer"))
        key = (sid, role, arm)
        require(
            key not in seen and sid in panel[split] and role in ROLES and arm in REVIEW,
            "Unexpected original grade",
        )
        seen.add(key)
        r = records[sid, arm]
        require(
            all(v[k] == r[k] for k in ("source", "context", "group"))
            and (v["png"], v["stop"], v["gloss"])
            == (r["old_png"], r["old_stop"], r["old_gloss"]),
            "Original card detached",
        )
        vote = votes[role][v["card"]]
        require(
            all(v[k] == vote[k] for k in ("fidelity", "reason", "uncertain")),
            "Original ballot differs",
        )
        same = matches[sid, arm]
        entry = dict(
            id=sid,
            group=v["group"],
            split=split,
            role=role,
            arm=arm,
            card=v["card"],
            source=v["source"],
            quote=v["context"],
            original_answer=r["old_png"],
            physical_answer=r["new_png"],
            original_stop=r["old_stop"],
            physical_stop=r["new_stop"],
            transferred=same,
            archived_comparator=arm == "archived",
            fidelity=v["fidelity"] if same else None,
            stopped_whole=v["stopped_whole"] if same else None,
        )
        count = outcome[role, split, arm]
        count["panel"] += 1
        count["transferred"] += same
        count["ungraded"] += not same
        count["whole"] += bool(entry["stopped_whole"])
        ledger.append(entry)
    require(len(seen) == 2 * 2 * 16 * 4 and len(checks) == 405, "Incomplete transfer")
    save(DEST / "parity.jsonl.gz", zipped_rows(checks))
    save(DEST / "judgments.jsonl.gz", zipped_rows(ledger))
    phase = {
        s: {
            m: sum(r["same"] for r in checks if r["split"] == s and r["mode"] == m)
            for m in MODES
        }
        for s in SPLITS
    }
    binding = {
        str(p): pin(p)
        for p in (
            NATIVE / "freeze.json",
            PHYSICAL / "freeze.json",
            PREVIOUS / "freeze.json",
            ASSESSED / "result.json",
            ASSESSED / "judgments.jsonl.gz",
            ASSESSED / "primary.ballot.json",
            ASSESSED / "secondary.ballot.json",
        )
    }
    result = dict(
        bindings=binding,
        files={f: pin(DEST / f) for f in ("parity.jsonl.gz", "judgments.jsonl.gz")},
        cohort_total_by_split={
            s: len({r["id"] for r in checks if r["split"] == s}) for s in SPLITS
        },
        matched_outputs=phase,
        reviewers={
            role: {s: {a: outcome[role, s, a] for a in REVIEW} for s in SPLITS}
            for role in ROLES
        },
        original_primary_gate=old_grade["primary_paired_gate"],
    )
    save(DEST / "result.json", encode(result))
    print(pin(DEST / "result.json"), phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physical_sha256")
    run(parser.parse_args().physical_sha256)
