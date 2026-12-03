"""Reserve the new free-writing DEV panel before fit; expose only native Chinese inputs."""

from hashlib import sha256
import io
from zipfile import ZipFile

from scripts import assess_visual_usage as audit
from scripts.etym import prepare_kaikki_chinese_senses as data

OUT = audit.ROOT / "references/evidence/visual_usage_planner_assessment"
OLD_FREEZE = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
RULE = "kaikki-planner-meaning-v1|"


def reserve():
    audit.require(
        audit.hashfile(data.RECEIPT) == audit.PREPARATION_SHA, "Changed release"
    )
    audit.require(
        audit.hashfile(audit.GEN / "freeze.json") == OLD_FREEZE,
        "Changed old archive seal",
    )
    old = audit.read(audit.GEN / "freeze.json")
    path = audit.GEN / "pixels.zip"
    audit.require(
        audit.hashfile(path) == old["files"]["pixels.zip"], "Wrong image archive"
    )
    mapping = audit.OUT / "review/F/mapping.json"
    prior_hash = audit.read(audit.OUT / "review/summary.json")["files"][
        "F/mapping.json"
    ]
    audit.require(audit.hashfile(mapping) == prior_hash, "Changed old source mapping")
    previous = {v["head_id"] for v in audit.read(mapping)["mapping"].values()}
    palette = data.palette()
    cases = []
    with ZipFile(path) as z:

        def digest(keys):
            buf = io.BytesIO()
            data.strip(keys, palette).save(buf, format="PNG")
            image = buf.getvalue()
            h = sha256(image).hexdigest()
            audit.require(z.read(h + ".png") == image, "Source differs from frozen PNG")
            return h

        for r in data.dev_sources():
            # English candidates in the general data adapter are never used here.
            cases.append(
                dict(
                    id=r["id"],
                    head=digest(r["head"]),
                    examples=[
                        dict(id=v["id"], png=digest(v["keys"])) for v in r["examples"]
                    ],
                )
            )
    audit.require(
        len(cases) == len({v["head"] for v in cases}) == 204
        and all(
            len(v["examples"]) == len({q["png"] for q in v["examples"]}) == 2
            for v in cases
        ),
        "Wrong source population",
    )
    audit.require(
        previous == set(audit.sampled_ids(cases)) and len(previous) == 24,
        "Previous meaning panel differs from original reservation",
    )
    eligible = [v for v in cases if v["id"] not in previous]
    panel = sorted(
        eligible, key=lambda v: (sha256((RULE + v["id"]).encode()).digest(), v["id"])
    )[:24]
    audit.save(
        OUT / "inputs.json",
        audit.encode(
            dict(
                cases=cases,
                archive=str(path.relative_to(audit.ROOT)),
                archive_sha256=old["files"]["pixels.zip"],
            )
        ),
    )
    packet = dict(
        preparation_sha256=audit.PREPARATION_SHA,
        registration_sha256=audit.hashfile(
            audit.ROOT / "references/visual_usage_planner_assessment_protocol.md"
        ),
        old_freeze=OLD_FREEZE,
        previous_source_mapping_sha256=prior_hash,
        previous_panel=sorted(previous),
        heads=len(cases),
        eligible_heads=len(eligible),
        sample_hash_prefix=RULE,
        inputs_sha256=audit.hashfile(OUT / "inputs.json"),
        panel=panel,
    )
    audit.save(OUT / "reservation.json", audit.encode(packet))
    print(audit.hashfile(OUT / "reservation.json"), len(panel))


if __name__ == "__main__":
    reserve()
