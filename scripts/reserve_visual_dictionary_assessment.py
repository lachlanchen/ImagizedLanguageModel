"""Reserve both usages of 32 previously ungraded Kaikki development headwords."""

import hashlib
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "references/evidence"
SOURCE_SHA = "9ca18378c952cbbf5447a9f0a94b99d61f0167908be411529dff2150d3d10d7b"
PREVIOUS_SHA = "6a2ed7ae4a31e67fa4c8d1dddc5e4950e475e78913b04d72028628e8f0437857"
PROTOCOL = EVIDENCE.parent / "visual_dictionary_writer_assessment_protocol.md"
SALT = "visual-dictionary-breadth-meaning-dev-v1|"
OUT = EVIDENCE / "visual_dictionary_assessment"


def pinned(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Changed input {path}")
    return json.loads(raw)


def reserve():
    cases = pinned(EVIDENCE / "visual_usage_planner_assessment/inputs.json", SOURCE_SHA)["cases"]
    previous = pinned(EVIDENCE / "visual_cue_assessment/reservation.json", PREVIOUS_SHA)
    groups = [previous["excluded_first"], previous["excluded_second"], [r["id"] for r in previous["panel"]]]
    excluded = {head for group in groups for head in group}
    population = {r["id"] for r in cases}
    if ([len(g) for g in groups] != [24, 24, 32] or len(excluded) != 80 or not excluded <= population
            or len(population) != len(cases) or len(population) != 204 or previous["inputs_sha256"] != SOURCE_SHA):
        raise ValueError("Earlier meaning panel or development population differs")
    eligible = [r for r in cases if r["id"] not in excluded]
    panel = sorted(eligible, key=lambda r: (hashlib.sha256((SALT + r["id"]).encode()).digest(), r["id"]))[:32]
    if (len({r["head"] for r in panel}) != 32 or len({q["id"] for r in panel for q in r["examples"]}) != 64
            or any(len(r["examples"]) != 2 or len({q["png"] for q in r["examples"]}) != 2 for r in panel)):
        raise ValueError("Panel has duplicate or missing sources")
    record = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "previous_reservation_sha256": PREVIOUS_SHA, "inputs_sha256": SOURCE_SHA,
              "preparation_sha256": previous["preparation_sha256"], "population": len(cases),
              "remaining": len(eligible), "excluded_panels": groups, "sampling_prefix": SALT,
              "panel": panel, "queries": 64}
    raw = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reservation.json"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Different reservation already exists")
    if not path.exists():
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    print(reserve())
