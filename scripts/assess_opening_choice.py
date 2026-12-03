"""Check the masked image readings and compare whole-source meaning in the four writers."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile

from scripts.assess_visual_clause_splice import ratings, sign_p
from scripts.train_discourse_twins import digest, save_json, single_owner

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/opening_choice"
WORK = ROOT / "artifacts/visual_opening_choice_review"
ARMS = ("choice", "no_bank", "splice", "boundary")
MEASURES = ("grammar", "meaning", "complete")


def read(name):
    return json.loads((PUBLIC / name).read_bytes())


def verify_packet():
    from scripts.evaluate_visual_clause_split import groups_from_png
    from scripts.natural_reason_data import runs

    rows = read("panel.json")
    ids = [x["id"] for x in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate opaque ID")
    lut = {}
    image_text = {}
    with ZipFile(PUBLIC / "panel_images.zip") as z:
        for r in rows:
            if set(r) != {"id", "source", "answer"}:
                raise ValueError("Unexpected reviewer field")
            for item, texts in ((r["source"], [r["source"]["text"]]), (r["answer"], r["answer"]["groups"])):
                name = item["png"]
                if name in image_text:
                    if image_text[name] != texts:
                        raise ValueError("Conflicting reading for identical pixels")
                    continue
                raw = z.read(name)
                if sha256(raw).hexdigest() + ".png" != name:
                    raise ValueError("Masked PNG identifier disagrees with its bytes")
                if groups_from_png(raw) != [list(runs(text)) for text in texts]:
                    raise ValueError("Masked transcript does not reproduce native word images")
                image_text[name] = texts
            key = (r["source"]["png"], r["answer"]["png"])
            if key in lut:
                raise ValueError("Identical source and answer must share one judgment")
            lut[key] = r["id"]
    if len({s for s, _ in lut}) != 32:
        raise ValueError("Expected 32 different masked sources")
    return rows, lut


def packet():
    rows, _ = verify_packet()
    blind = WORK / "blind"
    blind.mkdir(exist_ok=True)
    for reviewer in ("A", "B"):
        order = list(rows)
        random.Random("opening-choice-independent-" + reviewer).shuffle(order)
        lines = []
        for r in order:
            lines.extend([r["id"], "Source  " + r["source"]["text"],
                          "Answer  " + " || ".join(r["answer"]["groups"]),
                          "Images  " + r["source"]["png"] + "  " + r["answer"]["png"], ""])
        out = blind / f"{reviewer}.txt"
        content = "\n".join(lines)
        if out.exists() and out.read_text() != content:
            raise ValueError("Original review packet changed")
        out.write_text(content)
    with ZipFile(PUBLIC / "panel_images.zip") as z:
        names = {item["png"] for row in rows for item in (row["source"], row["answer"])}
        for name in names:
            out = blind / name
            if not out.exists():
                out.write_bytes(z.read(name))
            if digest(out) + ".png" != name:
                raise ValueError("Review copy differs from bound PNG")
    print(f"{len(rows)} distinct answers from 32 sources")


def freeze():
    rows, _ = verify_packet()
    roster = {row["id"] for row in rows}
    names = ["panel.json", "panel_images.zip", "review_A.json", "review_B.json"]
    for name in names[2:]:
        ratings(read(name), roster)
    save_new("frozen_reviews.json", dict(distinct=len(rows), files={name: digest(PUBLIC / name) for name in names}))


def save_new(name, values):
    dest = PUBLIC / name
    if dest.exists():
        raise FileExistsError(dest)
    save_json(dest, values)


def score():
    frozen = read("frozen_reviews.json")
    if any(digest(PUBLIC / name) != h for name, h in frozen["files"].items()):
        raise ValueError("Frozen images or judgments changed")
    rows, lut = verify_packet()
    roster = {r["id"] for r in rows}
    votes = [ratings(read(f"review_{name}.json"), roster) for name in ("A", "B")]
    cases = read("emissions.json")
    if len(cases) != 256 or len({x["id"] for x in cases}) != 256:
        raise ValueError("Expected 256 distinct emitted cases")
    arms = {a: Counter() for a in ARMS}
    pairs = {a: {m: Counter() for m in MEASURES} for a in ARMS[1:]}
    first = {a: {} for a in ARMS[1:]}
    linked = set()
    for case in cases[:32]:
        seen = {}
        for a in ARMS:
            ent = case["arms"][a]
            ident = lut[(case["source"] + ".png", ent["image"] + ".png")]
            if ent["id"] != ident:
                raise ValueError("Masked case differs from bound emission")
            linked.add(ident)
            mark = {k: all(v[ident][k] for v in votes) for k in MEASURES[:2]}
            mark["complete"] = mark["grammar"] and mark["meaning"]
            seen[a] = mark
            arms[a].update(mark)
        for a in ARMS[1:]:
            for m in MEASURES:
                x, y = seen["choice"][m], seen[a][m]
                label = ("both" if x else "loss") if y else ("gain" if x else "neither")
                pairs[a][m][label] += 1
                if m == "complete" and label in {"gain", "loss"}:
                    first[a].setdefault(label, dict(case=case["id"], source=case["source"], candidate=case["arms"]["choice"]["image"], control=case["arms"][a]["image"]))
    if roster != linked:
        raise ValueError("Unlinked review item or missing frozen score")
    cond = dict(complete=arms["choice"]["complete"] >= arms["boundary"]["complete"] + 4,
                fidelity=arms["choice"]["meaning"] >= arms["boundary"]["meaning"],
                gained_over_disabled=pairs["no_bank"]["complete"]["gain"] >= 1)
    save_new("language.json", dict(held=32, distinct=len(roster), totals=arms, paired=pairs,
             agreement={k:sum(votes[0][i][k] == votes[1][i][k] for i in roster) for k in MEASURES[:2]},
             first=first, sign_p_complete={a:sign_p(t["complete"]["gain"], t["complete"]["loss"]) for a,t in pairs.items()},
             conditions=cond, advance=all(cond.values()), bindings={n:digest(PUBLIC/n) for n in ["emissions.json","source_freeze.json","frozen_reviews.json","fit.json"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("packet","freeze","score"))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "review.lock"):
        {"packet":packet, "freeze":freeze, "score":score}[args.action]()
