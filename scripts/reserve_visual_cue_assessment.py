"""Reserve only Chinese inputs for the new DEV panel, before either cue fit."""

from hashlib import sha256

from scripts import assess_visual_usage as audit
from scripts import reserve_visual_usage_planner as previous

OUT = audit.ROOT / "references/evidence/visual_cue_assessment"
PROTOCOL = audit.ROOT / "references/visual_cue_writer_assessment_protocol.md"
PREVIOUS = "a01fde3b1af166f07444c3457c5cc614342d5cdc633626dfbf9a814f493d3b65"
SALT = "visual-cue-writer-meaning-dev-v1|"


def reserve():
    old_path = previous.OUT / "reservation.json"
    audit.require(audit.hashfile(old_path) == PREVIOUS, "Previous reservation changed")
    old = audit.read(old_path)
    path = previous.OUT / "inputs.json"
    audit.require(
        audit.hashfile(path) == old["inputs_sha256"], "Source manifest changed"
    )
    cases = audit.read(path)["cases"]
    first = set(old["previous_panel"])
    second = {c["id"] for c in old["panel"]}
    population = {c["id"] for c in cases}
    audit.require(
        len(population) == len(cases) == 204
        and len(first) == len(second) == 24
        and not first & second
        and first | second <= population,
        "Incorrect excluded heads",
    )
    eligible = [c for c in cases if c["id"] not in first | second]
    panel = sorted(
        eligible, key=lambda c: (sha256((SALT + c["id"]).encode()).digest(), c["id"])
    )[:32]
    audit.require(
        len(eligible) == 156
        and len({c["head"] for c in panel}) == 32
        and all(
            len(c["examples"]) == len({q["png"] for q in c["examples"]}) == 2
            for c in panel
        ),
        "Wrong meaning panel",
    )
    record = dict(
        protocol_sha256=audit.hashfile(PROTOCOL),
        previous_reservation_sha256=PREVIOUS,
        inputs_sha256=old["inputs_sha256"],
        preparation_sha256=old["preparation_sha256"],
        population=204,
        remaining=156,
        excluded_first=sorted(first),
        excluded_second=sorted(second),
        sampling_prefix=SALT,
        panel=panel,
        queries=64,
        primary_reader="Mill (model)",
        secondary_reader="separately assigned model session; descriptive",
    )
    audit.save(OUT / "reservation.json", audit.encode(record))
    print(audit.hashfile(OUT / "reservation.json"))


if __name__ == "__main__":
    reserve()
