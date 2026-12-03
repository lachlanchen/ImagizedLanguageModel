"""Join a separately sealed Duan reader ballot to the frozen source and arm assignment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import run_duan_glyph_writer as run

FIELDS = (
    "supported_material_explanation",
    "grammatical_readable",
    "complete",
    "unsupported_content",
)


def tally(packet, key, ballot, emissions):
    cards = {r["id"]: r for r in packet["cards"]}
    grades = {r["id"]: r for r in ballot["ballots"]}
    keys = key["mapping"]
    if (
        set(cards) != set(grades)
        or set(keys) != set(cards)
        or len(grades) != len(ballot["ballots"])
        or len(cards) != len(packet["cards"])
        or not ballot["reviewer"]
        or not ballot["prior_exposure"]
    ):
        raise ValueError("Incomplete or unbound ballot")
    sources = {
        r["id"]: r for r in emissions["cases"] if r["id"] in emissions["blind_sample"]
    }
    coverage = Counter()
    records = []
    twins = defaultdict(list)
    for ident, c in cards.items():
        g = grades[ident]
        link = keys[ident]
        arm = link["arm"]
        r = sources[link["id"]]
        if (
            not all(isinstance(g[k], bool) for k in FIELDS)
            or not g["reason"].strip()
            or c["lemma_png"] != r["source"] + ".png"
            or c["answer_png"] != r["arms"][arm]["png"] + ".png"
        ):
            raise ValueError("Invalid grade or different pictured output")
        coverage[link["id"], arm] += 1
        record = dict(
            id=ident,
            source_id=link["id"],
            arm=arm,
            has_reference=bool(c["authentic_notes"]),
            lemma_png=c["lemma_png"],
            answer_png=c["answer_png"],
            reference_pngs=[n["image"] for n in c["authentic_notes"]],
            **{k: g[k] for k in FIELDS},
        )
        records.append(record)
        twins[link["id"], c["answer_png"]].append(record)
    if coverage != Counter((i, a) for i in sources for a in run.ARMS):
        raise ValueError("Missing or duplicated source/arm")

    def counts(records):
        totals = {}
        for a in run.ARMS:
            group = [r for r in records if r["arm"] == a]
            totals[a] = dict(
                cards=len(group), **{f: sum(r[f] for r in group) for f in FIELDS}
            )
            totals[a]["all_positive_and_no_unsupported"] = sum(
                r["supported_material_explanation"]
                and r["grammatical_readable"]
                and r["complete"]
                and not r["unsupported_content"]
                for r in group
            )
        return totals

    return dict(
        reviewer=ballot["reviewer"],
        prior_exposure=ballot["prior_exposure"],
        cards=len(records),
        distinct_sources=len(sources),
        all=counts(records),
        attached=counts([r for r in records if r["has_reference"]]),
        unattached=counts([r for r in records if not r["has_reference"]]),
        same_source_and_output_repeated_groups=sum(len(v) > 1 for v in twins.values()),
        repeated_groups_with_disagreement={
            f: sum(len({r[f] for r in v}) > 1 for v in twins.values()) for f in FIELDS
        },
        judgments=records,
    )


def main(ballot_sha):
    p = run.PUBLIC
    ballot_path = p / "blind/ballot.json"
    if run.digest(ballot_path) != ballot_sha:
        raise ValueError("Ballot authentication failed")
    packet = p / "blind/packet.json"
    score = json.loads((p / "score.json").read_bytes())
    key_path = (
        p / "review_key.json"
        if (p / "review_key.json").exists()
        else run.WORK / "blind/key.json"
    )
    key = json.loads(key_path.read_bytes())
    ballot = json.loads(ballot_path.read_bytes())
    if (
        key["packet_sha256"] != run.digest(packet)
        or ballot["packet_sha256"] != key["packet_sha256"]
        or score["packet_sha256"] != key["packet_sha256"]
        or run.digest(p / "freeze.json") != key["freeze_sha256"]
        or run.digest(p / "emissions.json")
        != json.loads((p / "freeze.json").read_bytes())["files"]["emissions.json"]
    ):
        raise ValueError("Incorrect freeze or packet binding")
    result = tally(
        json.loads(packet.read_bytes()),
        key,
        ballot,
        json.loads((p / "emissions.json").read_bytes()),
    )
    result.update(
        ballot_sha256=ballot_sha,
        packet_sha256=run.digest(packet),
        key_sha256=run.digest(key_path),
        freeze_sha256=key["freeze_sha256"],
    )
    with TemporaryDirectory(dir=p) as tmp:
        stage = Path(tmp)
        (stage / "review_key.json").write_bytes(key_path.read_bytes())
        run.save(stage / "reading.json", result)
        for name in ("review_key.json", "reading.json"):
            (stage / name).replace(p / name)
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ballot-sha256", required=True)
    main(p.parse_args().ballot_sha256)
