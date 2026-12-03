"""Join a sealed, score-blind TRAIN ballot against its source attachments and cue spans."""

import argparse
from collections import Counter
import json
from zipfile import ZipFile
from io import BytesIO

from PIL import Image

from scripts.etym import audit_kaikki_translation_cues as audit
from scripts.etym import prepare_kaikki_chinese_senses as data

PUBLIC = audit.PUBLIC


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def grade(vote, target, allowed):
    selected = vote["selected"]
    check(
        selected is None
        or (
            isinstance(selected, int)
            and not isinstance(selected, bool)
            and selected in (0, 1)
        ),
        "Invalid definition selection",
    )
    check(
        isinstance(vote["distinguishes"], bool) and bool(vote["reason"].strip()),
        "Missing reasoning",
    )
    word = vote["word"]
    check(word is None or isinstance(word, str), "Invalid word")
    word = (word or "").strip().lower()
    checks = dict(
        attachment=selected == target,
        directional_witness=word in allowed,
        distinguishing=vote["distinguishes"],
    )
    return dict(**checks, passed=all(checks.values()))


def verify_evidence(census):
    """Reopen every retained participant PNG and compare the addressed word runs with TRAIN."""
    for p, h in census["files"].items():
        check(data.native.hashfile(PUBLIC / p) == h, f"Bad {p}")
    addresses = {
        r["id"]: r for r in data.native.read_rows(PUBLIC / "addresses.jsonl.gz")
    }
    keys = {}
    pngs = set()
    slices = 0
    with ZipFile(PUBLIC / "images.zip") as pics:
        texts = data.native.read_rows(data.PUBLIC / "train.jsonl.gz")
        for r, raw in zip(data.train(), texts, strict=True):
            check(r["id"] == raw["id"], "Training address order mismatch")
            if r["id"] not in addresses:
                continue
            loc = addresses[r["id"]]
            check(
                loc["loc"] == raw["loc"] and loc["head"] == raw["head"],
                "Raw locator mismatch",
            )
            for field, k in loc["png"].items():
                source = pics.read(k + ".png")
                check(data.digest_bytes(source) == k, "PNG content address mismatch")
                with Image.open(BytesIO(source)) as im:
                    check(data.read_strip(im) == r[field], "PNG source ink mismatch")
                pngs.add(k)
            keys[r["id"]] = r["gloss"]
            for w, expected in loc["spans"].items():
                for field, spans in expected.items():
                    for lo, hi in spans:
                        check(
                            0 <= lo < hi <= len(r[field]) and hi - lo == len(w),
                            "Invalid span",
                        )
                        check(
                            raw[field][lo:hi].lower() == w,
                            "Original word differs at tile address",
                        )
                        check(
                            (lo == 0 or not raw[field][lo - 1].isalpha())
                            and (hi == len(raw[field]) or not raw[field][hi].isalpha()),
                            "Partial word",
                        )
                        slices += 1
    check(
        len(keys) == census["eligible_links"]
        and len(pngs) == census["readback_verified_unique_pngs"],
        "PNG/row census mismatch",
    )
    pairs = set()
    reused = Counter()
    for r in data.native.read_rows(PUBLIC / "pairs.jsonl.gz"):
        a, b = r["rows"]
        check(tuple(sorted((a, b))) not in pairs and keys[a] != keys[b], "Invalid pair")
        pairs.add(tuple(sorted((a, b))))
        for rid, ws in zip(r["rows"], r["witnesses"], strict=True):
            check(
                ws and set(ws) <= addresses[rid]["spans"].keys(),
                "Missing witness address",
            )
            reused[rid] += 1
    check(
        set(reused) == set(keys)
        and len(pairs) == census["row_pairs_by_sides_with_exclusive_cue"]["2"],
        "Pairs do not cover address ledger",
    )
    return dict(
        native_pngs=len(pngs),
        training_links=len(keys),
        witness_occurrence_addresses=slices,
        qualifying_pairs=len(pairs),
    )


def score(ballot_sha):
    packet = PUBLIC / "blind/packet.json"
    ballot = PUBLIC / "blind/ballot.json"
    check(data.native.hashfile(ballot) == ballot_sha, "Ballot must match external seal")
    votes = json.loads(ballot.read_bytes())
    check(
        votes["packet_sha256"] == data.native.hashfile(packet),
        "Ballot for different packet",
    )
    census = json.loads((PUBLIC / "census.json").read_bytes())
    replay = verify_evidence(census)
    cards = json.loads(packet.read_bytes())["cases"]
    key = {r["id"]: r for r in data.native.read_rows(PUBLIC / "sample_key.jsonl.gz")}
    check(len(key) == len(cards) == 24, "Expected 24 fixed heads")
    rows = []
    for v, c in zip(votes["votes"], cards, strict=True):
        check(v["id"] == c["id"], "Wrong ballot order")
        k = key[v["id"]]
        sides = [
            grade(s, t, words)
            for s, t, words in zip(
                v["examples"], k["targets"], k["witnesses"], strict=True
            )
        ]
        rows.append(
            dict(id=v["id"], passed=all(s["passed"] for s in sides), sides=sides)
        )
    tally = Counter(s for r in rows for v in r["sides"] for s in v if v[s])
    count = sum(r["passed"] for r in rows)
    result = dict(
        protocol_sha256=audit.REG_SHA,
        census_sha256=data.native.hashfile(PUBLIC / "census.json"),
        ballot_sha256=ballot_sha,
        packet_sha256=votes["packet_sha256"],
        reader=votes["reviewer"],
        eligible_heads=census["eligible_pictured_heads"],
        reviewed=len(rows),
        passed_heads=count,
        side_counts=dict(tally),
        available_gate=census["eligible_pictured_heads"] >= 128,
        quality_gate=count >= 20,
        qualifies=census["eligible_pictured_heads"] >= 128 and count >= 20,
        checked_artifacts=replay,
        grades=rows,
    )
    audit.write_json(PUBLIC / "quality.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ballot-sha256", required=True)
    result = score(parser.parse_args().ballot_sha256)
    print(json.dumps({k: v for k, v in result.items() if k != "grades"}))
