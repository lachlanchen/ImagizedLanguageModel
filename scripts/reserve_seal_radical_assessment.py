"""Reserve fresh seal families using original source addresses only."""

from pathlib import Path
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_codh_source as codh
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows, sha

EVID = Path("references/evidence")
DATA = EVID / "shuowen_seal_gloss_data"
PREVIOUS = EVID / "seal_gloss_qwen/reservation.json"
PROTOCOL = Path("references/seal_radical_assessment_protocol.md")
OUT = EVID / "seal_radical_assessment"
SPLITS = ("dev", "test")
PREP_PIN = "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5"
PREVIOUS_PIN = "a452c33368392d8b4a04c3666acec38e975696642b12d064642e1b113ab81a0e"


def reserve():
    prep = DATA / "preparation.json"
    require(
        file_sha(prep) == PREP_PIN and file_sha(PREVIOUS) == PREVIOUS_PIN,
        "Changed source or exclusions",
    )
    bindings = {
        str(prep): PREP_PIN,
        str(PREVIOUS): PREVIOUS_PIN,
        str(PROTOCOL): file_sha(PROTOCOL),
    }
    prior = read(PREVIOUS)["cases"]
    excluded = {c["group"] for c in prior}
    require(len(excluded) == len(prior) == 48, "Wrong previous panel size")
    panel, counts = [], {}
    with codh.crop_archive() as load:
        for split, total in zip(SPLITS, (679, 707), strict=True):
            path = DATA / (split + ".sources.jsonl.gz")
            pin = read(prep)["files"][path.name]
            require(file_sha(path) == pin, "Changed source roster")
            bindings[str(path)] = pin
            rows = read_rows(path)
            require(
                len(rows) == total and all(r["split"] == split for r in rows),
                "Changed cohort",
            )
            blocked = {r["group"] for r in rows} & excluded
            require(
                blocked == {r["group"] for r in prior if r["split"] == split}
                and len(blocked) == 24,
                "Wrong split exclusions",
            )
            eligible = [r for r in rows if r["group"] not in excluded]
            rank = lambda r: sha(
                ("shuowen-radical-meaning-v1|" + split + "|" + r["id"]).encode()
            )
            selected = {}
            for r in sorted(eligible, key=lambda r: (rank(r), r["id"].encode())):
                selected.setdefault(r["group"], r)
            chosen = list(selected.values())[:24]
            require(len(chosen) == 24, "Insufficient eligible groups")
            for ordinal, r in enumerate(chosen):
                require(sha(load(r["id"])) == r["source"], "Different original crop")
                panel.append(
                    dict(
                        split=split,
                        id=r["id"],
                        source=r["source"],
                        group=r["group"],
                        ordinal=ordinal,
                        rank_sha256=rank(r),
                    )
                )
            counts[split] = dict(
                full_cases=len(rows),
                excluded_groups=len(blocked),
                eligible_cases=len(eligible),
                eligible_groups=len(selected),
                selected=len(chosen),
            )
    require(len({r["group"] for r in panel}) == 48, "Repeated family across splits")
    path = OUT / "reservation.json"
    save(path, encode(dict(bindings=bindings, cases=panel, counts=counts)))
    print(file_sha(path), bindings[str(PROTOCOL)], counts)


if __name__ == "__main__":
    reserve()
