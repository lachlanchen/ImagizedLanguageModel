"""Write genuine image replies, then join masked judgments to the frozen pixels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.evaluate_visual_boundary_origins import answer_png, read_answer
from scripts.evaluate_visual_clause_split import Pictures, Readback, check, digest, file_hash, load, raster, write_json
from scripts.natural_reason_data import ROOT, QUESTION, runs
from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.reason_passage import PassageReader

STUDY = "attested_openings"
WORK = ROOT / "artifacts" / STUDY
PUBLIC = ROOT / "references/evidence" / STUDY
MODEL = ROOT / "models" / STUDY
ARCHIVE = ROOT / "publication/ilm-nature/evidence/attested_opening_pages.zip"
ARMS = ("reader", "pooled", "context")
FLAGS = ("grounded", "two_sentences", "unsupported", "changed_fact", "standalone")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def emit():
    from ilm.visual_lm.attested_openings import OpeningWriter

    receipt = PUBLIC / "emissions.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    inputs = WORK / "inputs"
    pages = load(inputs / "pages.json")
    require(Counter(p["version"] for p in pages) == {"natural": 16, "changed": 8}, "Unexpected panel")
    require(len({p["case"] for p in pages}) == len(pages), "Nonunique page identifiers")
    reader_path = ROOT / "models/visual_reason_passage/contextual.npz"
    check(reader_path, "c943f3f56e55b50e84f2b06384372addc5fd19637cf5eeb086a8cae384c54e06")
    reader, writer = PassageReader(reader_path), OpeningWriter(MODEL)
    source_receipt = file_hash(PUBLIC / "inputs.json")
    fit_receipt = file_hash(PUBLIC / "fit.json")
    decoder = Readback([{"text": p["source"] + " " + p["head"]} for p in pages])
    question_blob = (inputs / "question.png").read_bytes()
    q = raster(question_blob)
    require(sum(read_runs(q), []) == runs(QUESTION), "Pictured question changed")
    ledger, blind = [], []
    with TemporaryDirectory(dir=WORK) as directory:
        temp = Path(directory)
        with ZipFile(temp / "answers.zip", "w") as out:
            pngs = Pictures(out)
            pngs.put("question.png", question_blob)
            for i, page in enumerate(pages):
                case = page["case"]
                blob = (inputs / page["path"]).read_bytes()
                require(digest(blob) == page["sha256"], f"Source image changed for {case}")
                img = raster(blob)
                rows = read_runs(img)
                require(rows[0] == runs(page["head"]) and sum(rows[1:], []) == runs(page["source"]), f"Source text differs from pixels at {case}")
                selected, (lo, hi) = reader.answer(img, q)
                require(selected == sum(rows[1:], [])[lo:hi+1] and selected, "Corrupt source selection")
                folder = f"{i:03d}"
                src_member = pngs.put(folder + "/source.png", blob)
                arms, choices = {}, {}
                for arm in ARMS:
                    groups, info = ([selected], {}) if arm == "reader" else writer.answer(rows[0], selected, arm)
                    output = answer_png(groups)
                    actual = read_answer(output)
                    require(actual == groups, f"Output groups differ at {case}/{arm}")
                    readback = decoder.decode(actual, page["head"] + " " + page["source"])
                    require(answer_png([runs(s) for s in readback]) == output, "Blind reading did not reproduce emitted pixels")
                    # Mask arbitrary display wrapping and arm identities. Identical
                    # sentences receive one vote, including different group layouts.
                    words = " ".join(" ".join(readback).split())
                    key = digest((case + "\x00" + words).encode())[:24]
                    choices[key] = words
                    name = pngs.put(folder + "/" + arm + ".png", output)
                    arms[arm] = dict(member=name, sha256=digest(output), response=key, readback=readback, operations=info)
                ledger.append(dict(case=case, source_member=src_member, passage_interval=[int(lo), int(hi)], arms=arms))
                blind.append(dict(case=case, head=page["head"], source=page["source"], fact=page.get("expected_fact"),
                                  choices=dict(sorted(choices.items()))))
        write_json(temp / "ledger.json", ledger)
        write_json(temp / "blind.json", blind)
        require(len(pngs.hashes) == 97, "Incomplete image archive")
        result = dict(sources=source_receipt, fit=fit_receipt, reader=file_hash(reader_path), roster=file_hash(inputs / "pages.json"),
                      images=pngs.hashes, ledger=file_hash(temp / "ledger.json"), blind=file_hash(temp / "blind.json"),
                      archive=file_hash(temp / "answers.zip"), cases=len(pages), emitted=3*len(pages),
                      unique_readings=sum(len(p["choices"]) for p in blind), script=file_hash(Path(__file__)))
        check(PUBLIC / "inputs.json", source_receipt)
        check(PUBLIC / "fit.json", fit_receipt)
        write_json(temp / "result.json", result)
        (temp / "answers.zip").replace(ARCHIVE)
        for name in ("ledger.json", "blind.json"):
            (temp / name).replace(WORK / name)
        (temp / "result.json").replace(receipt)
    print(json.dumps({k: result[k] for k in ("cases","emitted","unique_readings","archive")}))


def assess():
    result_path = PUBLIC / "result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    emissions = load(PUBLIC / "emissions.json")
    for path, key in ((ARCHIVE, "archive"), (WORK / "ledger.json", "ledger"), (WORK / "blind.json", "blind"),
                      (WORK / "inputs/pages.json", "roster"), (PUBLIC / "fit.json", "fit"), (PUBLIC / "inputs.json", "sources")):
        check(path, emissions[key])
    pages, blind, ledger = [load(WORK / name) for name in ("inputs/pages.json","blind.json","ledger.json")]
    votes = {}
    reviewers = {}
    for half in ("even", "odd"):
        path = PUBLIC / f"grades_{half}.json"
        expected = {(r["case"], choice) for r in blind[int(half == "odd")::2] for choice in r["choices"]}
        rows = load(path)
        require(len(rows) == len(expected) and {(r["case"],r["id"]) for r in rows} == expected, "Missing or repeated reviews")
        for r in rows:
            require(all(type(r[k]) is bool for k in FLAGS) and r["note"].strip(), "Invalid review")
            votes[r["case"],r["id"]] = r
        reviewers[half] = file_hash(path)
    cases, by_arm = {}, {}
    for p, q, line in zip(pages, blind, ledger, strict=True):
        case = p["case"]
        require(case == line["case"] == q["case"], "Order changed")
        per = {}
        for arm, a in line["arms"].items():
            joined = " ".join(" ".join(a["readback"]).split())
            require(q["choices"][a["response"]] == joined, "Masked answer mismatch")
            vote = votes[case,a["response"]]
            per[arm] = {k:vote[k] for k in FLAGS}
            per[arm]["complete"] = vote["grounded"] and vote["two_sentences"] and not vote["unsupported"]
            # A new layout or punctuation already present on the page gives no new wording credit.
            source_words = " ".join(p["source"].split()).split()
            answer_words = joined.split()
            copied = any(
                source_words[i:i+len(answer_words)] == answer_words for i in range(len(source_words)))
            per[arm]["novel_complete"] = per[arm]["complete"] and not copied
            per[arm]["new_standalone"] = vote["standalone"] and not copied
            require(not vote["standalone"] or vote["grounded"] and not vote["unsupported"], "Unsupported standalone credit")
        cases[case] = per
    for arm in ARMS:
        natural = [cases[p["case"]][arm] for p in pages if p["version"] == "natural"]
        counts = {k:sum(v[k] for v in natural) for k in ("grounded","two_sentences","unsupported","complete","novel_complete","standalone","new_standalone")}
        paired = []
        for edit in (p for p in pages if p["version"] == "changed"):
            original, = (p for p in pages if p["family"] == edit["family"] and p["version"] == "natural")
            paired.append(all(cases[p["case"]][arm]["grounded"] and cases[p["case"]][arm]["changed_fact"] and not cases[p["case"]][arm]["unsupported"]
                              for p in (original, edit)))
        require(len(natural)==16 and len(paired)==8, "Incomplete natural or paired count")
        by_arm[arm] = dict(**counts, paired=sum(paired))
    candidate = by_arm["context"]
    gate = (candidate["complete"] >= 4 and candidate["novel_complete"] >= 2 and
            all(candidate["complete"] > by_arm[a]["complete"] for a in ("reader","pooled")) and
            candidate["grounded"] >= by_arm["reader"]["grounded"] and candidate["paired"] >= 6)
    write_json(result_path, dict(counts=by_arm, qualifies=gate, cases=cases, reviews=reviewers,
                exploratory="Standalone (one or more complete sentences) and new standalone were added after reading masked examples, before unmasking; excluded from the gate.",
                unique_judgments=len(votes), emissions=file_hash(PUBLIC/"emissions.json"), archive=emissions["archive"],
                grading="Two implementation collaborators graded disjoint masked answer sets once. No independent human adjudication."))
    print(json.dumps(by_arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("emit", "assess"))
    args = parser.parse_args()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
    (emit if args.command == "emit" else assess)()
