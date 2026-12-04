"""Assign original definitions to derivatives sharing a pictured base and its gloss."""

from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import definition_count as language
from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.train_definition_count import FIT, bindings, encode, source_image

NATIVE_SHA = "7bdd4afd0c5eab766ed27f679e669ed440912a966348326329e37e88bd82d2dd"
FIT_SHA = "e60b0ef915067f88914d6967d842f886116324cb5d815074616cede5e553650d"
OUT = data.NATIVE.with_name("definition_count_same_base")
PROTOCOL = old.ROOT / "references/definition_count_same_base_protocol.md"
ARMS = (*language.MODES, "swap_head", "swap_affix", "overlap")


def choose_pairs(sources, split):
    buckets = defaultdict(list)
    for i, row in enumerate(sources):
        buckets[row["group"], row["base"], row["base_gloss"]].append(i)
    choices, counts = {}, Counter()
    for (group, _, _), indices in buckets.items():
        for left, right in combinations(indices, 2):
            a, b = sources[left], sources[right]
            if a["affix"] == b["affix"] or a["head"] == b["head"]:
                continue
            counts[group] += 1
            ids = sorted((a["id"], b["id"]))
            payload = json.dumps(["definition-count-base-v1", split, *ids], separators=(",", ":")).encode()
            rank = (old.digest(payload), *ids)
            if group not in choices or rank < choices[group][0]:
                choices[group] = (rank, left, right)
    for group, (rank, left, right) in sorted(choices.items(), key=lambda item: item[1][1:]):
        rows = sorted((sources[left], sources[right]), key=lambda r: r["id"])
        yield group, rank[0], counts[group], [left, right], rows


def arm(matrix, *, overlap=False):
    diagonal = matrix[0][0] + matrix[1][1]
    other = matrix[0][1] + matrix[1][0]
    margin = diagonal-other if overlap else other-diagonal
    tol = 0 if overlap else 1e-9
    choice = "correct" if margin > tol else "wrong" if margin < -tol else "tie"
    return dict(matrix=[[float(n) for n in row] for row in matrix], margin=float(margin), choice=choice)


def compare(rows, refs, models):
    pages = [language.Page.read(source_image(r)) for r in rows]
    senses = [refs[r["id"]]["definitions"] for r in rows]
    first = [values[0] for values in senses]
    pictures = [ink.answer(text) for text in first]
    result = dict(ids=[r["id"] for r in rows], heads=[r["head"] for r in rows],
                  base=rows[0]["base"], affixes=[r["affix"] for r in rows],
                  sources=[r["source"] for r in rows], targets=[old.digest(raw) for raw in pictures],
                  first_senses=first, available=first[0] not in senses[1] and first[1] not in senses[0])
    if not result["available"]:
        return result
    words = [language.target_words(raw) for raw in pictures]
    arms, synthetic = {}, {}
    for mode in ARMS:
        if mode == "overlap":
            vocab = [{p.head, p.base, p.affix, *p.gloss} for p in pages]
            matrix = [[Fraction(sum(word in source for word in target), len(target))
                       for target in words] for source in vocab]
            arms[mode] = arm(matrix, overlap=True)
            continue
        if mode in models:
            inputs, model = pages, models[mode]
        else:
            field = mode.removeprefix("swap_")
            raw = [ink.source(**{k: rows[1-i][k] if k == field else row[k] for k in ink.FIELDS})
                   for i,row in enumerate(rows)]
            inputs, model = [language.Page.read(png) for png in raw], models["ordered"]
            synthetic[mode] = [old.digest(png) for png in raw]
        arms[mode] = arm([[model.score(page, target) for target in words] for page in inputs])
    return dict(**result, arms=arms, synthetic_sources=synthetic)


def stats(rows):
    measures = {}
    for mode in ARMS:
        counts = Counter(r["arms"][mode]["choice"] for r in rows)
        paired = Counter((r["arms"]["ordered"]["choice"], r["arms"][mode]["choice"]) for r in rows)
        measures[mode] = dict(counts={k: counts[k] for k in ("correct", "tie", "wrong")},
                              transitions={a + "_to_" + b: v for (a,b),v in sorted(paired.items())})
    return measures


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    old.read(FIT / "fit.json", FIT_SHA)
    data.authorize_references(NATIVE_SHA)
    models = {mode: language.Model.load(FIT, mode) for mode in language.MODES}
    summaries, ledger = {}, []
    for split in data.SPLITS:
        selected = list(choose_pairs(list(data.sources(split)), split))
        refs = {r["id"]: r for r in data.references(split, NATIVE_SHA)}
        rows = [dict(split=split, group=g, rank=rank, eligible_source_pairs=n, source_order=order,
                     **compare(pair, refs, models)) for g,rank,n,order,pair in selected]
        keep = [r for r in rows if r["available"]]
        ties = [r for r in keep if r["arms"]["overlap"]["choice"] == "tie"]
        summaries[split] = dict(source_pairs=sum(r["eligible_source_pairs"] for r in rows),
                                families=len(rows), ambiguous=len(rows)-len(keep), retained=len(keep),
                                all=stats(keep), overlap_tied=len(ties), tied=stats(ties),
                                first_group={k:next((r["group"] for r in keep if r["arms"]["ordered"]["choice"]==k),
                                                    None) for k in ("correct", "wrong")})
        ledger.extend(rows)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        table = stage/"pairs.jsonl.gz"
        table.write_bytes(gzip.compress(b"".join(map(encode,ledger)), mtime=0))
        result = dict(files={table.name:old.sha(table)}, splits=summaries,
                      bindings=bindings([Path(__file__).resolve(), PROTOCOL, Path(language.__file__), FIT/"fit.json",
                                         data.NATIVE/"freeze.json", data.RECEIPT]))
        (stage/"result.json").write_bytes(encode(result))
        stage.rename(OUT)
    print(old.sha(OUT/"result.json"))


if __name__ == "__main__":
    run()
