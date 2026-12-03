"""Assemble separately masked source-only packets, seal ballots and join the three frozen arms."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts.etym import prepare_coordination_endpoint as data
from scripts.etym.audit_discourse_coverage import line, read, require, save, sha
from scripts.assess_visual_clause_splice import ratings, sign_p
from scripts.evaluate_visual_clause_split import Readback, groups_from_png
from scripts.natural_reason_data import runs
from scripts.train_visual_opening_choice import masked_panel

BASE = data.PUBLIC.parent
OUT = data.ROOT / "references/evidence/coordination_semantic"
WORK = data.ROOT / "artifacts/masked_revision_reading/packet_01"
REG = data.ROOT / "references/coordination_endpoint_semantic_protocol.md"
FROZEN = "4f93b3d4cff5c74d3552847223cd75d2426a8d1f629c3f8bcf1a1df0cebbbe2f"
IDS = "f5b96dabc26e66e078ff68f036f2a74117be931f3e8c237e4504b1289327c9a5"
ARMS = ("learned", "one_word", "boundary")
KEYS = ("grammar", "meaning", "agency", "scope")
WHO = ("A", "B")


def selected():
    require(sha(BASE / "freeze.json") == FROZEN, "Original PNG freeze changed")
    frozen = read(BASE / "freeze.json")
    for name, h in frozen["files"].items():
        require(sha(BASE / name) == h, "Frozen emissions changed")
    require(
        sha(data.PUBLIC / "preparation.json") == frozen["preparation_sha256"],
        "Source preparation changed",
    )
    require(
        sha(data.PUBLIC / data.LOC)
        == read(data.PUBLIC / "preparation.json")["roster_sha256"],
        "Roster changed",
    )
    locs = list(islice(data.prior.records(data.PUBLIC / data.LOC), 32))
    emits = list(islice(data.prior.records(BASE / "emissions.jsonl.gz"), 32))
    require(
        sha256("\n".join(x["id"] for x in locs).encode()).hexdigest() == IDS,
        "Registered IDs changed",
    )
    require(
        all(
            all(loc[k] == e[k] for k in ("id", "row", "offset", "length"))
            for loc, e in zip(locs, emits, strict=True)
        ),
        "Emission source addresses differ",
    )
    return locs, emits


def prepare():
    require(not (OUT / "packet_seal.json").exists(), "Packets already sealed")
    locs, emits = selected()
    texts = []
    with ZipFile(data.ZIP) as release, release.open(data.MEMBER) as member:
        for loc in locs:
            member.seek(loc["offset"])
            s, other = data.source_fields(member.read(loc["length"]))
            require(
                not other.strip()
                and sha256(s.encode()).hexdigest() == loc["source_text_sha256"],
                "Source spelling",
            )
            texts.append(s)
    decoder = Readback([dict(text=text) for text in texts])
    cases = []
    with TemporaryDirectory(dir=OUT) as tmp, ZipFile(BASE / "answers.zip") as original:
        stage = Path(tmp)
        with ZipFile(stage / "panel_images.zip", "x") as images:
            images.comment = b"DiscoFuse Wikipedia. Wikipedia contributors. CC BY-SA 3.0. Modified native images."
            added = set()

            def picture(digest):
                name = digest + ".png"
                raw = original.read(name)
                require(sha256(raw).hexdigest() == digest, "PNG checksum")
                if name not in added:
                    images.writestr(ZipInfo(name), raw)
                    added.add(name)
                return groups_from_png(raw)

            for e, s in zip(emits, texts, strict=True):
                o = e["original"]
                require(
                    picture(o["source"]) == [runs(s)],
                    "Source PNG does not match spelling",
                )
                case = dict(source=o["source"], source_text=s, arms={})
                for arm in ARMS:
                    h = o["arms"][arm]
                    g = picture(h)
                    lines = decoder.decode(g, s)
                    require([runs(t) for t in lines] == g, "Answer readback differs")
                    case["arms"][arm] = dict(image=h, text=lines)
                cases.append(case)
        for who in WHO:
            rows = masked_panel(cases)
            for row in rows:
                row["id"] = row["id"][:12]
            require(len({r["id"] for r in rows}) == len(rows), "Opaque ID collision")
            save(stage / f"panel_{who}.json", rows)
        names = ["panel_images.zip", *(f"panel_{w}.json" for w in WHO)]
        hashes = {n: sha(stage / n) for n in names}
        hashes["reviewer_instructions.md"] = sha(OUT / "reviewer_instructions.md")
        for n in names:
            (stage / n).replace(OUT / n)
        save(
            OUT / "packet_seal.json",
            dict(
                protocol_sha256=sha(REG),
                freeze_sha256=FROZEN,
                distinct=len(rows),
                sources=len(cases),
                arm_instances=32 * 3,
                files=hashes,
            ),
        )
    export()


def panels():
    seal = read(OUT / "packet_seal.json")
    require(
        seal["protocol_sha256"] == sha(REG) and seal["freeze_sha256"] == FROZEN,
        "Packet seal",
    )
    for n, h in seal["files"].items():
        require(sha(OUT / n) == h, "Packet file changed")
    lookup = {}
    seen = {}
    with ZipFile(OUT / "panel_images.zip") as z:
        for who in WHO:
            panel = read(OUT / f"panel_{who}.json")
            by_pair = {}
            for r in panel:
                require(
                    set(r) == {"id", "source", "answer"}
                    and set(r["source"]) == {"png", "text"}
                    and set(r["answer"]) == {"png", "groups"},
                    "Leak in reviewer schema",
                )
                for item, lines in (
                    (r["source"], [r["source"]["text"]]),
                    (r["answer"], r["answer"]["groups"]),
                ):
                    name = item["png"]
                    if name not in seen:
                        raw = z.read(name)
                        require(
                            sha256(raw).hexdigest() + ".png" == name
                            and groups_from_png(raw) == [runs(t) for t in lines],
                            "PNG word-image verification",
                        )
                        seen[name] = lines
                    require(seen[name] == lines, "Conflicting transcriptions")
                pair = r["source"]["png"], r["answer"]["png"]
                require(pair not in by_pair, "Duplicate pair")
                by_pair[pair] = r["id"]
            require(
                len(set(by_pair.values())) == len(by_pair) == seal["distinct"],
                "Duplicate ID",
            )
            lookup[who] = by_pair
        require(set(z.namelist()) == set(seen), "Unexpected panel images")
    require(
        lookup["A"].keys() == lookup["B"].keys()
        and set(lookup["A"].values()).isdisjoint(lookup["B"].values()),
        "Review panels differ",
    )
    return lookup


def export():
    panels()
    with ZipFile(OUT / "panel_images.zip") as z:
        for who in WHO:
            d = WORK / who
            d.mkdir(parents=True, exist_ok=True)
            (d / "instructions.md").write_bytes(
                (OUT / "reviewer_instructions.md").read_bytes()
            )
            rows = read(OUT / f"panel_{who}.json")
            save(d / "panel.json", rows)
            blocks = []
            for r in rows:
                s, a = r["source"], r["answer"]
                blocks.append(
                    "\n".join(
                        [
                            r["id"],
                            "Source  " + s["text"],
                            "Answer  " + " || ".join(a["groups"]),
                            "Images  " + s["png"] + " " + a["png"],
                        ]
                    )
                )
            (d / "readings.txt").write_text("\n\n".join(blocks) + "\n")
            for name in z.namelist():
                (d / name).write_bytes(z.read(name))


def votes(rows, ids):
    lut = ratings(rows, ids)
    for r in lut.values():
        require(
            set(r) == {"id", "note", *KEYS}
            and all(isinstance(r[k], bool) for k in KEYS),
            "Ballot schema",
        )
        require(
            not r["meaning"] or (r["agency"] and r["scope"]),
            "Whole-meaning/component disagreement",
        )
    return lut


def seal_votes():
    require(not (OUT / "ballot_seal.json").exists(), "Ballots already frozen")
    luts = panels()
    files = {}
    for who in WHO:
        src = WORK / who
        votes(read(src / "ballot.json"), set(luts[who].values()))
        require(
            (src / "familiarity.txt").read_text().strip(),
            "Missing prior-exposure declaration",
        )
    for who in WHO:
        for n in ("ballot.json", "familiarity.txt"):
            dest = OUT / f"{who}_{n}"
            dest.write_bytes((WORK / who / n).read_bytes())
            files[dest.name] = sha(dest)
    save(
        OUT / "ballot_seal.json",
        dict(packet_sha256=sha(OUT / "packet_seal.json"), files=files),
    )


def score():
    require(not (OUT / "result.json").exists(), "Assessment already published")
    seal = read(OUT / "ballot_seal.json")
    require(
        seal["packet_sha256"] == sha(OUT / "packet_seal.json"), "Packet binding changed"
    )
    for n, h in seal["files"].items():
        require(sha(OUT / n) == h, "Ballot changed")
    luts = panels()
    ballots = {
        w: votes(read(OUT / f"{w}_ballot.json"), set(luts[w].values())) for w in WHO
    }
    _, emits = selected()
    official = read(BASE / "result.json")
    require(
        official["freeze_sha256"] == FROZEN
        and sha(BASE / "scores.jsonl.gz") == official["scores_sha256"],
        "Exact-score binding",
    )
    exacts = islice(data.prior.records(BASE / "scores.jsonl.gz"), 32)
    measures = (*KEYS, "complete")
    totals = {judge: {a: Counter() for a in ARMS} for judge in (*WHO, "both")}
    paired = {a: {k: Counter() for k in measures} for a in ARMS[1:]}
    agreement = {k: Counter() for k in measures}
    exact_records = []
    pages = []

    def flags(r):
        return {**{k: r[k] for k in KEYS}, "complete": r["grammar"] and r["meaning"]}

    marks = {}
    for pair in luts["A"]:
        a, b = [flags(ballots[w][luts[w][pair]]) for w in WHO]
        marks[pair] = dict(A=a, B=b, both={k: a[k] and b[k] for k in measures})
        for k in measures:
            agreement[k][str(int(a[k])) + str(int(b[k]))] += 1
    used = set()
    for e, ref in zip(emits, exacts, strict=True):
        require(e["id"] == ref["id"], "Exact roster mismatch")
        o = e["original"]
        row = dict(id=e["id"], source=o["source"], arms={})
        for arm in ARMS:
            h = o["arms"][arm]
            pair = o["source"] + ".png", h + ".png"
            used.add(pair)
            m = marks[pair]
            for w in totals:
                totals[w][arm].update(m[w])
            exact = h == ref.get("reference")
            require(exact == ref[arm]["joint"], "Reference-image identity")
            row["arms"][arm] = dict(
                answer=h,
                ratings={w: luts[w][pair] for w in WHO},
                both=m["both"],
                exact=exact,
            )
        gold = [v for v in row["arms"].values() if v["exact"]]
        if gold:
            v = gold[0]
            require(
                all(v["answer"] == other["answer"] for other in gold),
                "Multiple exact answers",
            )
            m = marks[row["source"] + ".png", v["answer"] + ".png"]
            exact_records.append(
                dict(
                    id=e["id"],
                    source=row["source"],
                    answer=v["answer"],
                    A=m["A"]["meaning"],
                    B=m["B"]["meaning"],
                )
            )
        for arm in ARMS[1:]:
            for k in measures:
                a, b = [row["arms"][name]["both"][k] for name in ("learned", arm)]
                paired[arm][k][
                    "both" if a and b else "gain" if a else "loss" if b else "neither"
                ] += 1
        pages.append(row)
    require(used == marks.keys(), "Unlinked masked item")
    result = dict(
        pages=pages,
        totals=totals,
        paired=paired,
        agreement=agreement,
        sign_p={
            a: sign_p(p["complete"]["gain"], p["complete"]["loss"])
            for a, p in paired.items()
        },
        exact_records=exact_records,
        exact_meaning_loss_either=sum(not (r["A"] and r["B"]) for r in exact_records),
        exact_meaning_loss_both=sum(not (r["A"] or r["B"]) for r in exact_records),
        distinct=len(marks),
        original_exact_result_sha256=sha(BASE / "result.json"),
        ballot_seal_sha256=sha(OUT / "ballot_seal.json"),
    )
    masked = {item["id"]: item for item in read(OUT / "panel_A.json")}
    with (OUT / "catalogue.jsonl").open("xb") as stream:
        for page in pages:
            answers = {}
            for arm, answer in page["arms"].items():
                entry = answers.get(answer["answer"])
                if entry is None:
                    ids = answer["ratings"]
                    item = masked[ids["A"]]
                    entry = dict(
                        source_id=page["id"],
                        source=item["source"],
                        answer=item["answer"],
                        arms=[],
                        exact_reference=answer["exact"],
                        both_pass=answer["both"],
                        ballots={w: ballots[w][ids[w]] for w in WHO},
                    )
                    answers[answer["answer"]] = entry
                entry["arms"].append(arm)
            for entry in answers.values():
                stream.write(line(entry))
    result["catalogue_sha256"] = sha(OUT / "catalogue.jsonl")
    save(OUT / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "export", "seal", "score"))
    action = cli.parse_args().action
    {"prepare": prepare, "export": export, "seal": seal_votes, "score": score}[action]()
