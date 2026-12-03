"""Independently recount the semantic ballots by sets of PNG identities and page ordinals."""

from hashlib import sha256
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import prepare_coordination_endpoint as data
from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.recount_coordination_endpoint import png_words

OUT = data.ROOT / "references/evidence/coordination_semantic"
BASE = data.PUBLIC.parent
MEASURES = ("grammar", "meaning", "agency", "scope", "complete")
ARMS = ("learned", "one_word", "boundary")


def main():
    result, seal = (read(OUT / n) for n in ("result.json", "ballot_seal.json"))
    require(
        sha(OUT / "ballot_seal.json") == result["ballot_seal_sha256"], "Ballot binding"
    )
    for name, digest in seal["files"].items():
        require(sha(OUT / name) == digest, "Ballot payload")
    decisions, orders, images = {}, [], {}
    with ZipFile(OUT / "panel_images.zip") as z:
        for judge in "AB":
            panel, rows = (
                read(OUT / f"panel_{judge}.json"),
                read(OUT / f"{judge}_ballot.json"),
            )
            by_id = {
                r["id"]: (r["source"]["png"][:-4], r["answer"]["png"][:-4])
                for r in panel
            }
            orders.append(list(by_id.values()))
            require(
                len(by_id)
                == len(rows)
                == len(set(by_id.values()))
                == len({r["id"] for r in rows}),
                "Ballot roster",
            )
            passed = {m: set() for m in MEASURES}
            for row in rows:
                pair = by_id[row["id"]]
                for m in MEASURES:
                    yes = (
                        row[m] if m != "complete" else row["grammar"] and row["meaning"]
                    )
                    if yes:
                        passed[m].add(pair)
            decisions[judge] = passed
            for item in panel:
                for name, lines in (
                    (item["source"]["png"], [item["source"]["text"]]),
                    (item["answer"]["png"], item["answer"]["groups"]),
                ):
                    if name in images:
                        require(images[name] == lines, "Inconsistent mask transcripts")
                        continue
                    blob = z.read(name)
                    require(
                        sha256(blob).hexdigest() + ".png" == name, "Panel pixel binding"
                    )
                    require(
                        png_words(blob)
                        == tuple(tuple(map(data.old.render, t.split())) for t in lines),
                        "Panel pixels differ from transcription",
                    )
                    images[name] = lines
    unique = set(orders[0])
    require(unique == set(orders[1]) and orders[0] != orders[1], "Shuffles")
    decisions["both"] = {m: decisions["A"][m] & decisions["B"][m] for m in MEASURES}
    for m in MEASURES:
        a, b = decisions["A"][m], decisions["B"][m]
        confusion = {
            "00": len(unique - (a | b)),
            "10": len(a - b),
            "01": len(b - a),
            "11": len(a & b),
        }
        require(
            all(result["agreement"][m].get(k, 0) == v for k, v in confusion.items()),
            "Agreement",
        )
    emits = list(islice(data.prior.records(BASE / "emissions.jsonl.gz"), 32))
    scores = list(islice(data.prior.records(BASE / "scores.jsonl.gz"), 32))
    ordinal = {}
    exact = set()
    for arm in ARMS:
        pairs = [(e["original"]["source"], e["original"]["arms"][arm]) for e in emits]
        require(len(set(pairs)) == 32, "Page incidence")
        for i, (pair, score) in enumerate(zip(pairs, scores, strict=True)):
            require(
                emits[i]["id"] == score["id"] == result["pages"][i]["id"],
                "Release order",
            )
            if score[arm]["joint"]:
                exact.add(pair)
        for judge, passed in decisions.items():
            for m in MEASURES:
                hits = {i for i, pair in enumerate(pairs) if pair in passed[m]}
                ordinal[judge, arm, m] = hits
                require(len(hits) == result["totals"][judge][arm][m], "Arm total")
    for other in ARMS[1:]:
        for m in MEASURES:
            a, b = [ordinal["both", arm, m] for arm in ("learned", other)]
            t = result["paired"][other][m]
            require(
                (
                    t.get("gain", 0),
                    t.get("loss", 0),
                    t.get("both", 0),
                    t.get("neither", 0),
                )
                == (len(a - b), len(b - a), len(a & b), 32 - len(a | b)),
                "Paired totals",
            )
    require(
        exact == {(r["source"], r["answer"]) for r in result["exact_records"]},
        "Exact-reference coverage",
    )
    require(
        len(exact - decisions["both"]["meaning"]) == result["exact_meaning_loss_either"]
        and len(exact - (decisions["A"]["meaning"] | decisions["B"]["meaning"]))
        == result["exact_meaning_loss_both"],
        "Exact-reference meaning losses",
    )
    save(
        OUT / "verification.json",
        dict(
            verified=True,
            unselected_first_sources=32,
            arm_instances=96,
            distinct_source_answer_pairs=len(unique),
            distinct_pngs_checked=len(images),
            exact_sources_checked=len(exact),
            result_sha256=sha(OUT / "result.json"),
            verifier_sha256=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
