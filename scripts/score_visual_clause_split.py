"""Combine masked meaning judgments against frozen image identities."""

from scripts.evaluate_visual_clause_split import ARMS, EVIDENCE, WORK, check, digest, file_hash, load, write_json


def main():
    result = EVIDENCE / "assessment.json"
    if result.exists():
        raise FileExistsError(result)
    frozen = load(WORK / "prediction_freeze.json")
    for name in ("blind.json","ledger.json","panels.json"):
        check(WORK / name, frozen["files"][name])
    blind = load(WORK / "blind.json")
    grades = {}
    axes = ("grammatical_both","participants","facts")
    for i, label in enumerate(("even","odd")):
        part = load(WORK / f"grade_{label}.json")
        wanted = {(r["case"], k) for r in blind[i::2] for k in r["choices"]}
        assert {(r["case"], r["id"]) for r in part} == wanted and len(part) == len(wanted)
        for row in part:
            assert all(type(row[a]) is bool for a in axes) and row["note"].strip()
            grades[(row["case"],row["id"])] = row
    ledger = {row["case"]:row["arms"] for row in load(WORK / "ledger.json")}
    for q in blind:
        for arm in ARMS:
            rec = ledger[q["case"]][arm]
            assert rec["id"] == digest(("visual_clause_split|" + q["case"] + "|" + rec["png"]).encode())[:24]
            g = grades[(q["case"],rec["id"])]
            assert not g["grammatical_both"] or rec["sentences"] == 2
    panels = load(WORK / "panels.json")
    counts = {}
    for panel in ("unselected","disagreement"):
        counts[panel] = {}
        for arm in ARMS:
            cases = panels[panel]
            rows = [grades[(k,ledger[k][arm]["id"])] for k in cases]
            counts[panel][arm] = dict(n=len(cases),complete=sum(all(row[a] for a in axes) for row in rows),
                                        **{a:sum(r[a] for r in rows) for a in axes})
    u, d = (counts[k] for k in ("unselected","disagreement"))
    gates = dict(six=u["referent"]["complete"] >= 6, beats_comma=u["referent"]["complete"] > u["comma"]["complete"],
                 three_more=d["referent"]["complete"] >= d["literal"]["complete"] + 3)
    reviews = EVIDENCE / "masked_reviews.json"
    write_json(reviews, list(grades.values()))
    write_json(result,dict(emissions=file_hash(EVIDENCE/"emissions.json"),masked=file_hash(WORK/"blind.json"),
                           reviews=file_hash(reviews),unique_outputs=len(grades),overlap=panels["overlap"],
                           rubric=list(axes),review="Two model-based readers, disjoint masked source halves, one judgment per distinct output within a source.",
                           panels=counts,criteria=gates,qualified=all(gates.values())))


if __name__ == "__main__":
    main()
