"""Prepare and audit two-sentence training targets against authentic dictionary ink."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.natural_reason_data import ROOT, QUESTION, page as pictured_page, runs
from scripts.evaluate_visual_clause_split import as_png, grouped_picture, groups_from_png, picture, raster, read_runs
from scripts.fit_grounded_optical_rewrite import member

BASE = ROOT / "datasets/ilm_etym"
CARDS = BASE / "origin_reasons"
OUT = BASE / "origin_sentences"
WORK = ROOT / "artifacts/grounded_origin_sentences"
ATLAS = ROOT / "models/paired_reason_revision/atlas.zip"


def h(text):
    return sha256(text.encode()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(name, obj):
    p = OUT / name
    if p.exists():
        raise FileExistsError(p)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(p)


def prepare():
    old = records(CARDS / "grounded_training.jsonl") + records(CARDS / "causal_edits_train.jsonl")
    sources = {r["source_sha"] for r in old}
    heads = {r["head"].casefold() for r in old}
    training = [r for r in records(CARDS/"locators.jsonl") if r["split"] == "train"]
    families = {r["family"] for r in training if r["source_sha"] in sources or r["head"].casefold() in heads}
    order = lambda r: h("grounded-two-sentence-training-1|" + r["source_sha"])
    picked = []
    for r in sorted(training, key=order):
        if r["family"] in families or r["head"].casefold() in heads or r["source_sha"] in sources:
            continue
        picked.append(dict(index=len(picked), head=r["head"], sense=r["sense"], family=r["family"], source_sha=r["source_sha"]))
        families.add(r["family"])
        if len(picked) == 48:
            break
    assert len(picked) == 48
    targets = {(r["head"], r["sense"], r["source_sha"]): r for r in picked}
    with gzip.open(BASE/"en/etymology_text_00.jsonl.gz", "rt", encoding="utf8") as f:
        for n, p in enumerate(map(json.loads, f)):
            key = p["word"], p["etymology_number"], h(p["text"])
            if key in targets and "source" not in targets[key]:
                targets[key].update(source=p["text"], release_row=n)
    assert all(h(r["source"]) == r["source_sha"] for r in picked)
    save("pages.json", picked)


def reachable(groups, forms):
    words = [word for group in groups for word in runs(group)]
    return sum(word in forms for word in words), len(words)


def assess():
    pages = json.loads((OUT/"pages.json").read_text())
    with ZipFile(ATLAS) as z:
        atlas = {z.read(s) for s in z.namelist() if s.endswith(".ink")}
    totals = Counter()
    result = []
    for offset, suffix in enumerate(("even","odd")):
        answers = json.loads((WORK/f"answers_{suffix}.json").read_text())
        reviews = json.loads((WORK/f"review_{suffix}.json").read_text())
        assert [r["index"] for r in answers] == [r["index"] for r in reviews] == list(range(offset,48,2))
        for a, v in zip(answers,reviews,strict=True):
            page = pages[a["index"]]
            assert v["source_sha"] == a["source_sha"] == page["source_sha"]
            groups, witnesses = a["sentences"], a["evidence"]
            assert isinstance(groups,list) and isinstance(witnesses,list) and len(groups)==len(witnesses) in (0,2)
            assert v["note"].strip() and type(v["accepted"]) is bool
            spans = []
            for sentence, quote in zip(groups, witnesses, strict=True):
                assert sentence.strip() and quote.strip() and quote in page["source"]
                i = page["source"].index(quote)
                spans.append([i,i+len(quote)])
            if not groups:
                assert a["note"].strip() and not v["accepted"]
            row = dict(a, evidence_offsets=spans, reviewer_accepted=v["accepted"], reviewer_note=v["note"])
            if groups:
                totals['authored'] += 1
            if v["accepted"]:
                totals['accepted'] += 1
                words = set(runs(page["head"]) + runs(page["source"]))
                copied, total = reachable(groups, words)
                extended, check_total = reachable(groups, words | atlas)
                assert total == check_total and total
                row["ink_coverage"] = dict(source=copied, source_and_atlas=extended, words=total)
                totals.update(words=total,source_words=copied,atlas_or_source_words=extended,
                              exact_source=int(copied==total),exact_source_and_atlas=int(extended==total))
            result.append(row)
    # The PNG archive is a training target pack. Each word must survive the same
    # optical readback used for native replies in the held evaluation.
    png_name = "training_pngs.zip"
    temporary = OUT / (png_name + ".tmp")
    with ZipFile(temporary, "w") as archive:
        q = as_png(picture(runs(QUESTION)))
        assert groups_from_png(q) == [runs(QUESTION)]
        member(archive, "question.png", q)
        for row in sorted(result, key=lambda r:r["index"]):
            if not row["reviewer_accepted"]:
                continue
            source = pages[row["index"]]
            src = as_png(pictured_page(source))
            restored = read_runs(raster(src))
            assert restored[0] == runs(source["head"]) and sum(restored[1:], []) == runs(source["source"])
            targets = [runs(s) for s in row["sentences"]]
            dst = as_png(grouped_picture(targets))
            assert groups_from_png(dst) == targets
            prefix = f"{row['index']:03d}"
            member(archive, prefix+"/page.png", src)
            member(archive, prefix+"/target.png", dst)
            row["images"] = dict(prefix=prefix, page_sha256=sha256(src).hexdigest(), target_sha256=sha256(dst).hexdigest())
    assert not (OUT/png_name).exists()
    temporary.replace(OUT/png_name)
    save("reviews.json", sorted(result,key=lambda r:r["index"]))
    save("result.json",dict(counts=dict(totals), qualifies=totals["accepted"]>=32, required=32,
                            atlas=str(ATLAS.relative_to(ROOT)),atlas_sha256=sha256(ATLAS.read_bytes()).hexdigest(),
                            selection_sha256=sha256((OUT/"pages.json").read_bytes()).hexdigest(),
                            training_pngs_sha256=sha256((OUT/png_name).read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","assess"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    (prepare if args.phase == "prepare" else assess)()
