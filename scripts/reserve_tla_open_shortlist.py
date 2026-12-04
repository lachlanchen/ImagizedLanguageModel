"""Independently select an unseen Egyptian word in each of 24 components per split."""

from collections import defaultdict
import json

from scripts.reserve_tla_open_forms import OUT, ROOT, SPLITS, check, native

PARENT = "c3cc75436cd1a465150d302e292885260d7414fd1c373df291683a3549977a0d"
SPEC = ROOT / "references/tla_open_form_shortlist_assessment.md"
OUTPUT = OUT / "shortlist_reservation.json"


def rank(parts):
    return native.H(native.dump(parts)), parts[-1].encode("utf-8")


def run():
    check(native.file_hash(OUT / "reservation.json") == PARENT, "Changed enrollment")
    original = json.loads((OUT / "reservation.json").read_bytes())
    selected = {}
    for split in SPLITS:
        name = split + ".sources.jsonl.gz"
        check(native.file_hash(OUT / name) == original["files"][name], "Changed split")
        by_component = defaultdict(list)
        for row in native.records(OUT / name):
            for w in row["words"]:
                if w["oov"]:
                    by_component[row["component"]].append(dict(
                        id=w["id"], line_id=row["id"], component=row["component"], source=row["source"],
                        position=w["position"], word=w["word"], focal_png=w["focal_png"]))
        ranked = sorted(by_component, key=lambda c: rank(["tla-open-lemma-components-v1", split, c]))
        selected[split] = [min(by_component[c], key=lambda w: rank(["tla-open-lemma-words-v1", split, c, w["id"]]))
                           for c in ranked[:24]]
        check(len(selected[split]) == 24, "Insufficient components")
    result = dict(reservation_sha256=PARENT, protocol_sha256=native.file_hash(SPEC),
                  script_sha256=native.file_hash(__file__), cases=selected)
    payload = native.dump(result) + b"\n"
    if OUTPUT.exists():
        check(OUTPUT.read_bytes() == payload, "Existing shortlist differs")
    else:
        OUTPUT.write_bytes(payload)
    print(native.H(payload))


if __name__ == "__main__":
    run()
