"""Test the two assignments of true definitions to different families with the same affix."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from ilm import definition_count as language
from scripts.etym import definition_count_data as data
from scripts.etym import affix_definition_data as old
from scripts.train_definition_count import FIT, source_image, encode


OUT = data.NATIVE.with_name("definition_count_pairs")
PROTOCOL = old.ROOT / "references/definition_count_pairing_protocol.md"


def pairs(sources):
    by_affix = defaultdict(list)
    for src in sources:
        by_affix[src["affix"]].append(src)
    for affix in sorted(by_affix):
        pool = sorted(by_affix[affix], key=lambda r:(old.digest(("definition-count-match-v1|"+r["id"]).encode()),r["id"]))
        while pool:
            first = pool.pop(0)
            i = next((i for i,r in enumerate(pool) if r["group"] != first["group"]), None)
            if i is None:
                break
            yield first, pool.pop(i)


def label(diff, tolerance=1e-9):
    if diff > tolerance:
        return "correct"
    if diff < -tolerance:
        return "incorrect"
    return "tied"


def compare(first, second, references, models):
    src = [first, second]
    pics = [language.Page.read(source_image(r)) for r in src]
    swapped = [language.Page.read(source_image(r,src[1-i]["base_gloss"])) for i,r in enumerate(src)]
    meanings = [references[r["id"]]["definitions"][0] for r in src]
    images = [ink.answer(t) for t in meanings]
    words = [language.target_words(p) for p in images]
    vocab = [{p.head, p.base, *p.gloss} for p in pics]
    match = [[Fraction(sum(w in source for w in target),len(target)) for target in words] for source in vocab]
    overlap = match[0][0] + match[1][1] - match[0][1] - match[1][0]
    scores, outcomes = {}, {"overlap":label(overlap,0)}
    for mode, model in [*models.items(),("exchanged",models["ordered"])]:
        inputs = swapped if mode=="exchanged" else pics
        losses = [[model.score(p, ws) for ws in words] for p in inputs]
        diff = losses[0][1] + losses[1][0] - losses[0][0] - losses[1][1]
        scores[mode] = dict(bits=losses,correct_assignment_saves_bits=diff)
        outcomes[mode] = label(diff)
    return dict(ids=[r["id"] for r in src],groups=[r["group"] for r in src],affix=first["affix"],
                heads=[r["head"] for r in src],sources=[r["source"] for r in src],targets=[old.digest(im) for im in images],
                equal_meaning=meanings[0]==meanings[1],equal_base=first["base"]==second["base"],
                zero_overlap=all(x==0 for row in match for x in row),overlap_difference=str(overlap),
                scores=scores,outcomes=outcomes)


def totals(rows):
    result = {}
    for arm in (*language.MODES,"exchanged","overlap"):
        counts = Counter(r["outcomes"][arm] for r in rows)
        result[arm] = {k:counts[k] for k in ("correct","tied","incorrect")}
        result[arm]["half_tie_accuracy"] = (counts["correct"]+0.5*counts["tied"])/len(rows) if rows else None
    return result


def run(native_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    data.authorize_references(native_sha)
    models={mode:language.Model.load(FIT,mode) for mode in language.MODES}
    results, ledger = {}, []
    for split in data.SPLITS:
        sources=list(data.sources(split))
        refs={r["id"]:r for r in data.references(split,native_sha)}
        rows=[compare(a,b,refs,models) for a,b in pairs(sources)]
        results[split]=dict(pairs=len(rows),unmatched=len(sources)-2*len(rows),
                            affixes=len({r["affix"] for r in rows}),heads=len({h for r in rows for h in r["heads"]}),
                            families=len({g for r in rows for g in r["groups"]}),identical_targets=sum(r["equal_meaning"] for r in rows),
                            identical_base=sum(r["equal_base"] for r in rows),all=totals(rows),
                            overlap_ties=totals([r for r in rows if r["outcomes"]["overlap"]=="tied"]),
                            zero_overlap=totals([r for r in rows if r["zero_overlap"]]))
        ledger.extend(dict(split=split,**r) for r in rows)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"release"
        stage.mkdir()
        path=stage/"pairs.jsonl.gz"
        path.write_bytes(gzip.compress(b"".join(map(encode,ledger)),mtime=0))
        result=dict(native_sha256=native_sha,protocol_sha256=old.sha(PROTOCOL),code_sha256=old.sha(Path(__file__)),
                    ledger_sha256=old.sha(path),splits=results)
        (stage/"result.json").write_bytes(encode(result))
        stage.rename(OUT)
    print(old.sha(OUT/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha",required=True)
    run(p.parse_args().native_sha)
