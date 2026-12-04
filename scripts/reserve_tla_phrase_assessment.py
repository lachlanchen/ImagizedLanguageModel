"""Reserve numerical lines, exchange donors and two representative panels without labels."""

from collections import defaultdict
from hashlib import sha256
import json

from scripts import assess_visual_usage as audit
from scripts.etym import (
    tla_glossary_translation_data as data,
    tla_translation_data as original,
)
from scripts.reserve_tla_glossary_assessment import EVIDENCE, ROOT, priority
from scripts.reserve_tla_translation import SPLITS, checked, decode

PROTOCOL = ROOT / "references/tla_phrase_assessment_protocol.md"
PROTOCOL_SHA = "ffd61c267476c3e24a56da38469bdd539cd68f8e860782d2f93944dbc0f26c9e"
UPSTREAM_SHA = "50abeeb4d3af7043cdb97671475fc079c3ce1ee7df93378505794a31f58abeef"
PRIOR_SHA = "b849c69aa0a5cadb4c19893c79e24b006f914121665eafa524b17d7633000515"
NATIVE = EVIDENCE / "tla_phrase_translation"
RELAY = EVIDENCE / "tla_phrase_relay"
PUB = EVIDENCE / "tla_phrase_assessment"
ARMS = ("context", "ink", "nearest", "exchanged")
require = audit.require


def choose(split, rows, excluded):
    retained = [dict(r) for r in rows if r["component"] not in excluded]
    groups = defaultdict(list)
    for row in retained:
        groups[row["component"]].append(row)
    require(
        len(groups) >= 24, "Fewer than 24 components after prior-component exclusions"
    )
    components = sorted(
        groups, key=lambda c: priority("tla-phrase-component-v1", split, c)
    )[:24]
    selected = [
        min(
            groups[c], key=lambda r: priority("tla-phrase-source-v1", split, c, r["id"])
        )["id"]
        for c in components
    ]
    for i, row in enumerate(retained):
        for offset in range(1, len(retained)):
            other = retained[(i + offset) % len(retained)]
            if other["component"] != row["component"]:
                row["donor_id"] = other["id"]
                break
        require("donor_id" in row, "Missing different-component donor")
    return retained, selected


def reserve():
    checked(PROTOCOL, PROTOCOL_SHA)
    checked(data.RECEIPT, UPSTREAM_SHA)
    prior = json.loads(
        checked(EVIDENCE / "tla_glossary_assessment/reservation.json", PRIOR_SHA)
    )["cases"]
    excluded = {r["component"] for cohort in prior.values() for r in cohort}
    old_ids = {r["id"] for cohort in prior.values() for r in cohort}
    old_pngs = {r["source"] for cohort in prior.values() for r in cohort}
    require(
        len(excluded) == len(old_ids) == 32, "Previous component selection mismatch"
    )
    fit_keys, fit_components, fit_ids = set(), set(), set()
    for r in original.train():
        fit_keys.add(r.source)
        fit_components.add(r.component)
        fit_ids.add(r.id)
    cases = {}
    panel = {}
    counts = {}
    for sp in SPLITS:
        rows = []
        for ordinal, r in enumerate(data.inputs(sp)):
            require(
                decode(r.png) == r.source
                and r.source not in fit_keys
                and r.component not in fit_components
                and r.id not in fit_ids,
                "Previously trained source, component or ID",
            )
            rows.append(
                dict(
                    id=r.id,
                    component=r.component,
                    corpus=r.corpus,
                    row=r.row,
                    original_ordinal=ordinal,
                    source=sha256(r.png).hexdigest(),
                )
            )
        cases[sp], panel[sp] = choose(sp, rows, excluded)
        keep = cases[sp]
        require(
            all(len({r[k] for r in keep}) == len(keep) for k in ("id", "source"))
            and not old_pngs.intersection(r["source"] for r in keep)
            and not old_ids.intersection(r["id"] for r in keep),
            "Repeated source or prior selected address",
        )
        counts[sp] = dict(
            upstream_sources=len(rows),
            upstream_components=len({r["component"] for r in rows}),
            excluded_components=len({r["component"] for r in rows} & excluded),
            excluded_selected=sum(r["id"] in old_ids for r in rows),
            excluded_collateral=sum(
                r["component"] in excluded and r["id"] not in old_ids for r in rows
            ),
            sources=len(keep),
            components=len({r["component"] for r in keep}),
            panel=len(panel[sp]),
        )
    for k in ("id", "source", "component"):
        require(
            not {r[k] for r in cases["dev"]}.intersection(r[k] for r in cases["test"]),
            "New splits overlap: " + k,
        )
    result = dict(
        protocol_sha256=PROTOCOL_SHA,
        upstream_sha256=UPSTREAM_SHA,
        prior_reservation_sha256=PRIOR_SHA,
        exclusions=sorted(excluded),
        counts=counts,
        cases=cases,
        panel=panel,
    )
    audit.save(PUB / "reservation.json", audit.encode(result))
    print(json.dumps(counts), audit.hashfile(PUB / "reservation.json"))


if __name__ == "__main__":
    reserve()
