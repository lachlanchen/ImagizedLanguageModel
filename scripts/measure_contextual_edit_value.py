"""Measure the formal value of context where one edit determines the page utility."""

from collections import defaultdict
from zipfile import ZipFile

from ilm.visual_lm.optical_rewrite import optical_words
from scripts.fit_grounded_optical_rewrite import raster
from scripts.natural_reason_data import word
from scripts.test_contextual_optical_edit import (
    RESULT,
    WORK,
    file_hash,
    read,
    write_json,
)


def main():
    dest = RESULT / "single_edit_value.json"
    if dest.exists():
        raise FileExistsError(dest)
    stats = read(RESULT / "assessment.json")
    grades = {
        k: g
        for i in (1, 2)
        for k, g in read(RESULT / f"reading-{i}.json")["grades"].items()
    }
    rows = {r["case"]: r["arms"] for r in read(WORK / "ledger.json")}
    by_rule = defaultdict(list)
    with ZipFile(WORK / "emissions.zip") as archive:
        for q in read(WORK / "blind.json"):
            case = q["case"]
            arms = rows[case]
            edits = arms["always"]["edits"]
            if not case.startswith("wiki/") or len(edits) != 1:
                continue
            pos, width, _ = edits[0]
            words = q["source"].split()
            ink = optical_words(raster(archive.read(arms["copy"]["member"])))
            assert ink == [word(w) for w in words]
            phrase = " ".join(words[pos : pos + width])
            g = grades[arms["always"]["id"]]
            gain = int(g["faithful"] and g["grammatical"] and g["reworded"]) - int(
                g["damaged"]
            )
            options = {a: arms[a]["changed"] for a in arms}
            for a, edited in options.items():
                assert arms[a]["png"] == arms["always" if edited else "copy"]["png"]
            by_rule[phrase].append((case, gain, options))
    grouped = []
    for phrase, cases in sorted(by_rule.items()):
        gains = sum(d > 0 for _, d, _ in cases)
        harms = sum(d < 0 for _, d, _ in cases)
        free = gains
        fixed = max(0, gains - harms)
        assert free - fixed == min(gains, harms)
        measured = {
            a: sum(d * opts[a] for _, d, opts in cases)
            for a in ("always", "copy", "context", "rule")
        }
        for arm, score in measured.items():
            assert free - score == sum(
                abs(d) for _, d, opts in cases if opts[arm] != (d > 0)
            )
        grouped.append(
            dict(
                phrase=phrase,
                cases=[c for c, _, _ in cases],
                gain=gains,
                loss=harms,
                tie=len(cases) - gains - harms,
                oracle_by_case=free,
                oracle_by_phrase=fixed,
                value=free - fixed,
                actual=measured,
            )
        )

    def total(key):
        return sum(g[key] for g in grouped)

    values = {
        key: total(key)
        for key in (
            "gain",
            "loss",
            "tie",
            "oracle_by_case",
            "oracle_by_phrase",
            "value",
        )
    }
    n = sum(len(g["cases"]) for g in grouped)
    magnitudes = sum(abs(g["gain"] - g["loss"]) for g in grouped)
    assert 2 * values["value"] == values["gain"] + values["loss"] - magnitudes
    actual = {
        a: sum(g["actual"][a] for g in grouped)
        for a in ("always", "copy", "context", "rule")
    }
    report = dict(
        n=n,
        reviewed=stats["wiki"],
        rules=len(grouped),
        singletons=sum(len(g["cases"]) == 1 for g in grouped),
        mixed_sign=sum(bool(g["gain"] and g["loss"]) for g in grouped),
        **values,
        actual=actual,
        regret={a: values["oracle_by_case"] - v for a, v in actual.items()},
        groups=grouped,
        assessment=file_hash(RESULT / "assessment.json"),
    )
    write_json(dest, report)
    print({k: v for k, v in report.items() if k != "groups"})


if __name__ == "__main__":
    main()
