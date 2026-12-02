"""Recount the missing keep denominator for every learned source-phrase rewrite."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from zipfile import ZipFile

from ilm.visual_lm.optical_rewrite import OpticalRewrite, optical_words
from scripts.fit_grounded_optical_rewrite import MODEL, RECEIPTS, WORK, raster
from scripts.natural_reason_data import digest


def main():
    dest = RECEIPTS / "vote_denominators.json"
    if dest.exists():
        raise FileExistsError(dest)
    receipt = json.loads((RECEIPTS / "fit.json").read_text())
    assert digest(MODEL) == receipt["rules"]
    assert digest(WORK / "training.zip") == receipt["private"]["training.zip"]
    model = OpticalRewrite(MODEL)
    names = defaultdict(set)
    rows = json.loads((WORK / "split.json").read_text())
    source_text = (
        (WORK.parents[1] / "data/asset_valid/asset.valid.orig").read_text().splitlines()
    )
    targets = json.loads((WORK / "readback.json").read_text())
    counts = defaultdict(Counter)
    with ZipFile(WORK / "training.zip") as z:
        for group in rows["training"]:
            for index in rows["row_indices"][group]:
                src = optical_words(raster(z.read(f"{index}/source.png")))
                for w, t in zip(src, source_text[index].split(), strict=True):
                    names[w].add(t)
                intervals = []
                for i in range(len(src)):
                    for width in range(1, min(4, len(src) - i) + 1):
                        key = tuple(src[i : i + width])
                        if key in model.rules:
                            intervals.append((i, i + width, key))
                if not intervals:
                    continue
                for j in range(10):
                    target = optical_words(raster(z.read(f"{index}/ref-{j}.png")))
                    ops = SequenceMatcher(
                        None, src, target, autojunk=False
                    ).get_opcodes()
                    for a, b, key in intervals:
                        status = "other"
                        for label, l, r, t, u in ops:
                            if label == "equal" and l <= a and r >= b:
                                status = "kept"
                                break
                            if (
                                label == "replace"
                                and (l, r) == (a, b)
                                and tuple(target[t:u]) == model.rules[key]
                            ):
                                status = "selected"
                                break
                        counts[key][status] += 1
    assert len(counts) == len(model.rules)
    results = []
    for key, out in model.rules.items():
        assert all(len(names[w]) == 1 for w in key)
        right = [targets[sha256(w).hexdigest()] for w in out]
        assert all(len(vals) == 1 for vals in right)
        c = counts[key]
        results.append(
            dict(
                source=" ".join(next(iter(names[w])) for w in key),
                output=" ".join(vals[0] for vals in right),
                opportunities=c.total(),
                selected=c["selected"],
                kept=c["kept"],
                other=c["other"],
            )
        )
    results.sort(key=lambda v: v["source"])
    dest.write_text(
        json.dumps(
            dict(fit=digest(RECEIPTS / "fit.json"), rules=results),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    for r in results:
        if r["source"] in {"numerous", "one of the"}:
            print(r)


if __name__ == "__main__":
    main()
