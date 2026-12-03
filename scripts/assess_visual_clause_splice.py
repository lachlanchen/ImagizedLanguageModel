"""Freeze two independent reviews, then measure complete free-writing gains."""

import argparse
from collections import Counter
from hashlib import sha256
from math import comb
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.train_discourse_twins import digest, save_json, single_owner

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "references/evidence/clause_splice"
WORK = ROOT / "artifacts/clause_splice"
ARMS = ("copy", "no_copy", "ordered", "boundary")


def read(path):
    return json.loads(path.read_bytes())


def ratings(rows, roster):
    if len(rows) != len(roster) or {r["id"] for r in rows} != roster:
        raise ValueError("Incomplete or duplicated blind review")
    for r in rows:
        if (
            any(not isinstance(r[key], bool) for key in ("grammar", "meaning"))
            or not isinstance(r["note"], str)
            or not r["note"].strip()
        ):
            raise ValueError(
                "Each response requires both Boolean judgments and a reason"
            )
    return {r["id"]: r for r in rows}


def packet():
    dest = P / "review_packet.json"
    if dest.exists():
        raise FileExistsError(dest)
    fit = read(P / "fit.json")
    for name, h in fit["files"].items():
        if digest(P / name) != h:
            raise ValueError(f"Changed frozen writer output {name}")
    panel = read(P / "panel.json")
    band = fit["band"]
    with ZipFile(P / "answers.zip") as z:

        def verify(h):
            return sha256(z.read(h + ".png")).hexdigest() == h

        if not verify(band["source"]):
            raise ValueError("Band source hash changed")
        items = {}
        for ent in band["arms"].values():
            h = ent["image"]
            if not verify(h):
                raise ValueError("Band output hash changed")
            key = sha256(
                ("visual-clause-splice/1/" + band["source"] + "/" + h).encode()
            ).hexdigest()
            items[key] = dict(
                id=key,
                source=dict(text=band["source_text"], png=band["source"] + ".png"),
                answer=dict(groups=ent["text"], png=h + ".png"),
            )
    save_json(dest, sorted(panel + list(items.values()), key=lambda r: r["id"]))


def freeze():
    dest = P / "frozen_reviews.json"
    if dest.exists():
        raise FileExistsError(dest)
    panel = read(P / "review_packet.json")
    roster = {r["id"] for r in panel}
    if not roster or len(roster) != len(panel):
        raise ValueError("Invalid masked roster")
    files = [
        "panel.json",
        "review_packet.json",
        "panel_images.zip",
        "review_A.json",
        "review_B.json",
    ]
    for name in files[-2:]:
        ratings(read(P / name), roster)
    save_json(
        dest,
        dict(files={name: digest(P / name) for name in files}, distinct=len(roster)),
    )


def sign_p(gain, loss):
    n = gain + loss
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n)


def assess(rows, panels):
    totals = {arm: Counter() for arm in ARMS}
    contrasts = {
        a: {criterion: Counter() for criterion in ("grammar", "meaning", "complete")}
        for a in ARMS[1:]
    }
    first = {a: {} for a in ARMS[1:]}
    for row in rows:
        outcomes = {}
        for arm in ARMS:
            ref = row["arms"][arm]["id"]
            both = {k: all(p[ref][k] for p in panels) for k in ("grammar", "meaning")}
            both["complete"] = both["grammar"] and both["meaning"]
            outcomes[arm] = both
            totals[arm].update({k: int(v) for k, v in both.items()})
        for arm, by_criterion in contrasts.items():
            for criterion, hist in by_criterion.items():
                x, y = outcomes["copy"][criterion], outcomes[arm][criterion]
                outcome = (
                    ("both" if y else "gain") if x else ("loss" if y else "neither")
                )
                hist[outcome] += 1
                if criterion == "complete" and outcome in ("gain", "loss"):
                    first[arm].setdefault(
                        outcome,
                        dict(
                            case=row["id"],
                            source=row["source"],
                            candidate=row["arms"]["copy"]["image"],
                            control=row["arms"][arm]["image"],
                        ),
                    )
    prob = {
        a: sign_p(x["complete"]["gain"], x["complete"]["loss"])
        for a, x in contrasts.items()
    }
    return totals, contrasts, first, prob


def score():
    from scripts.evaluate_visual_clause_split import groups_from_png
    from scripts.natural_reason_data import runs

    dest = P / "language.json"
    if dest.exists():
        raise FileExistsError(dest)
    frozen = read(P / "frozen_reviews.json")
    for name, sha in frozen["files"].items():
        if digest(P / name) != sha:
            raise ValueError("Frozen judgment or panel changed")
    panel = {r["id"]: r for r in read(P / "panel.json")}
    all_ids = {r["id"] for r in read(P / "review_packet.json")}
    votes = [
        ratings(read(P / name), all_ids) for name in ("review_A.json", "review_B.json")
    ]
    rows = read(P / "emissions.json")
    if isinstance(rows, dict):
        rows = rows["held"]
    if len(rows) != 256 or len({r["id"] for r in rows}) != 256:
        raise ValueError("Invalid release roster")
    reviewed = rows[:32]
    if {r["arms"][a]["id"] for r in reviewed for a in ARMS} != set(panel):
        raise ValueError("Masked panel is not exactly the first 32 free outputs")
    for r in reviewed:
        for a in ARMS:
            ent = r["arms"][a]
            masked = panel[ent["id"]]
            if (
                masked["answer"]["png"] != ent["image"] + ".png"
                or masked["source"]["png"] != r["source"] + ".png"
            ):
                raise ValueError("Image identity differs across panel and release")
    totals, paired, examples, pvals = assess(reviewed, votes)
    band = read(P / "fit.json")["band"]
    with ZipFile(P / "answers.zip") as z:
        raw = z.read(band["arms"]["copy"]["image"] + ".png")
        groups = groups_from_png(raw)
    target = [
        runs("The band was allowed to perform their scheduled concert ."),
        runs("The band left for their next destination , Armenia , without hassle ."),
    ]
    band_exact = [list(g) for g in groups] == [list(g) for g in target]
    band_id = sha256(
        (
            "visual-clause-splice/1/"
            + band["source"]
            + "/"
            + band["arms"]["copy"]["image"]
        ).encode()
    ).hexdigest()
    band_faithful = all(v[band_id]["grammar"] and v[band_id]["meaning"] for v in votes)
    conditions = dict(
        more_than_no_copy=totals["copy"]["complete"]
        >= totals["no_copy"]["complete"] + 4,
        more_than_ordered=totals["copy"]["complete"]
        >= totals["ordered"]["complete"] + 4,
        fidelity=totals["copy"]["meaning"] >= totals["ordered"]["meaning"],
        band_active=band_faithful,
    )
    agreement = {
        k: sum(votes[0][i][k] == votes[1][i][k] for i in panel)
        for k in ("grammar", "meaning")
    }
    save_json(
        dest,
        dict(
            frozen=digest(P / "frozen_reviews.json"),
            fit=digest(P / "fit.json"),
            emissions=digest(P / "emissions.json"),
            band_id=band_id,
            held=32,
            unique_readings=len(panel),
            totals=totals,
            paired=paired,
            first=examples,
            sign_p_complete=pvals,
            agreement=agreement,
            band_exact_active=band_exact,
            conditions=conditions,
            extend=all(conditions.values()),
        ),
    )
    print(dest.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("packet", "freeze", "score"))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "review.lock"):
        if args.action == "packet":
            packet()
        elif args.action == "freeze":
            freeze()
        else:
            score()


if __name__ == "__main__":
    main()
