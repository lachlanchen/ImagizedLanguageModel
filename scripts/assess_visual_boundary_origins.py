"""Join the frozen masked assessments to their original dictionary answer images."""
from zipfile import ZipFile

from scripts.evaluate_visual_boundary_origins import ARMS, PUBLIC, WORK, verify_receipt
from scripts.evaluate_visual_clause_split import check, digest, file_hash, load, write_json
from scripts.fit_grounded_optical_rewrite import member
from scripts.natural_reason_data import ROOT
from scripts.score_pictured_subject_pointer import paired

ARCHIVE = ROOT / "publication/ilm-nature/evidence/visual_boundary_origins.zip"


def main():
    dest = PUBLIC / "assessment.json"
    if dest.exists():
        raise FileExistsError(dest)
    emissions = verify_receipt(PUBLIC / "emissions.json")
    check(PUBLIC / "sources.json", emissions["source_receipt_sha256"])
    source = verify_receipt(PUBLIC / "sources.json")
    blind = load(WORK / "blind.json")
    ledger = {r["case"]: r for r in load(WORK / "ledger.json")}
    assert len(blind) == 24 and list(ledger)[:24] == [q["case"] for q in blind]
    fields = ("grounded", "grammatical_both")
    votes = {}
    for i, half in enumerate(("even", "odd")):
        expected = {(q["case"], k) for q in blind[i::2] for k in q["choices"]}
        rows = load(WORK / f"grade_{half}.json")
        assert len(rows) == len(expected) and {(r["case"], r["id"]) for r in rows} == expected
        for row in rows:
            assert row["note"].strip() and all(type(row[f]) is bool for f in fields)
            votes[row["case"], row["id"]] = row

    cases = {}
    for q in blind:
        case = q["case"]
        cases[case] = {}
        for arm in ARMS:
            ans = ledger[case]["arms"][arm]
            assert ans["id"] == digest(("masked-origin-answer-1|" + case + "|" + ans["png"]).encode())[:20]
            assert ans["readback"] == q["choices"][ans["id"]]
            vote = votes[case, ans["id"]]
            credits = {f: vote[f] for f in fields}
            credits["complete"] = all(credits.values())
            assert any(ans["readback"]) or not any(credits.values())
            cases[case][arm] = credits
    totals = {arm: {f: sum(row[arm][f] for row in cases.values()) for f in (*fields, "complete")} for arm in ARMS}
    diffs = {arm: paired([x["learned"]["complete"] for x in cases.values()], [x[arm]["complete"] for x in cases.values()]) for arm in ("reader", "literal")}
    passed = totals["learned"]["complete"] >= 6 and all(d["net"] > 0 for d in diffs.values())
    staged = ARCHIVE.with_suffix(".tmp")
    with ZipFile(staged, "w") as dst:
        for filename in ("inputs.zip", "emissions.zip"):
            with ZipFile(WORK / filename) as z:
                for name in z.namelist():
                    b = z.read(name)
                    if filename == "emissions.zip":
                        assert digest(b) == emissions["png_sha256"][name]
                    member(dst, name, b)
        assert len(dst.namelist()) == len(set(dst.namelist())) == 241
    staged.replace(ARCHIVE)
    write_json(PUBLIC / "masked_reviews.json", list(votes.values()))
    write_json(dest, dict(sources=file_hash(PUBLIC/"sources.json"), emissions=file_hash(PUBLIC/"emissions.json"),
               review=file_hash(PUBLIC/"masked_reviews.json"), panel=len(blind), distinct_judgments=len(votes),
               counts=totals, paired=diffs, qualified=passed, cases=cases,
               release=source["release"]["attribution"], archive=file_hash(ARCHIVE)))


if __name__ == "__main__":
    main()
