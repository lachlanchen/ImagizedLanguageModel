"""Archive the first supplied-choice hit and miss and the first exact free opening."""

from collections import defaultdict
from zipfile import ZipFile

from scripts.assess_shuowen_context import NATIVE, OUT, SPLITS, entries, pin
from scripts.reserve_shuowen_context import sha
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_usage_data as data


def extract():
    result = read(OUT / "numerical.json")
    for filename, digest in result["files"].items():
        require(pin(OUT / filename) == digest, "Changed assessed ledger")
    pairs = entries(OUT / "pairs.jsonl.gz")
    exact = entries(OUT / "exact.jsonl.gz")
    wanted = defaultdict(dict)
    for split in SPLITS:
        primary = [r for r in pairs if r["split"] == split and r["kind"] == "primary"]
        for name, score in (("first_assignment_hit", 1), ("first_assignment_miss", 0)):
            pair = next(
                (r for r in primary if r["decisions"]["ordered"] == score), None
            )
            wanted[split][name] = (
                None
                if pair is None
                else dict(pair=pair["ids"], rows=[], costs=pair["costs"]["ordered"])
            )
        block = [r for r in exact if r["split"] == split]
        for name, hit in (("first_free_exact", True), ("first_free_miss", False)):
            case = next(
                (r for r in block if r["arms"]["ordered"]["exact"] == hit), None
            )
            wanted[split][name] = (
                None if case is None else dict(pair=[case["id"]], rows=[])
            )
        lookup = {r["id"]: r for r in block}
        targets = {r["id"]: r for r in data.references(split, result["native"])}
        with ZipFile(NATIVE / (split + ".pixels.zip")) as z:
            for exemplar in wanted[split].values():
                if exemplar is None:
                    continue
                for sid in exemplar["pair"]:
                    r = lookup[sid]
                    gold = targets[sid]
                    o = r["arms"]["ordered"]
                    v = dict(
                        id=sid,
                        xu_id=r["xu_id"],
                        head=gold["head"],
                        reference=r["gloss"],
                        answer=o["gloss"],
                        stop=o["stop"],
                        source=r["source"],
                        context=r["context"],
                        target_png=r["target_png"],
                        answer_png=o["png"],
                        wording_seen_in_fit=o["wording_seen"],
                    )
                    for key, ext in (
                        ("source", ".jpg"),
                        ("context", ".png"),
                        ("target_png", ".png"),
                        ("answer_png", ".png"),
                    ):
                        if v[key] is None:
                            continue
                        name = v[key] + ext
                        raw = (
                            gold["target_png_bytes"]
                            if key == "target_png"
                            else z.read(name)
                        )
                        require(sha(raw) == v[key], "Detached specimen")
                        save(OUT / "specimens" / name, raw)
                    exemplar["rows"].append(v)
    path = OUT / "numerical_specimens.json"
    save(path, encode(wanted))
    print(pin(path))


if __name__ == "__main__":
    extract()
