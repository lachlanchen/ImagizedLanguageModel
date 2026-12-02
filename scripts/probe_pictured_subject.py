"""Audit equivalent output surfaces and the frozen pointer's response to new historical ink."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ilm.visual_lm.subject_pointer import PicturedSubjectWriter
from scripts.evaluate_pictured_subject_pointer import EVIDENCE, MODEL, WORK, ROOT, ARMS
from scripts.evaluate_visual_clause_split import (
    as_png, check, digest, file_hash, grouped_picture, groups_from_png, load, raster, write_json,
)
from scripts.fit_grounded_optical_rewrite import Pictures
from scripts.probe_clause_referent_ink import oracle_word


def surface_case(writer, source, groups, decision, exact, outputs, case):
    words, = groups_from_png(source)
    spans, logits = writer.score_spans(raster(source), decision["splice"])
    probs = np.exp(np.asarray(logits, dtype=np.float64) - max(logits))
    probs /= probs.sum()
    path = int(np.argmax(probs))
    start, end = spans[path]
    assert list(spans[path]) == decision["selected_span"]
    surface = [tuple(words[a:b]) for a,b in spans]
    masses = defaultdict(float)
    addresses = defaultdict(list)
    for i, (ink, weight) in enumerate(zip(surface,probs,strict=True)):
        masses[ink] += float(weight)
        addresses[ink].append(i)
    best = max(masses, key=masses.get)
    position = max(addresses[best], key=lambda i: probs[i])
    assert abs(sum(masses.values()) - 1) < 1e-10
    regret = masses[best] - masses[surface[path]]
    assert -1e-12 <= regret <= masses[best] - probs[position] + 1e-12
    assert tuple(groups[1][:end-start]) == surface[path]
    changed = best != surface[path]
    if changed:
        actual = [groups[0], list(best) + groups[1][end-start:]]
        png = as_png(grouped_picture(actual))
        assert groups_from_png(png) == actual
        outputs.put(f"{case}/pooled.png", png)
    reference = exact["model_splice_longest_opening_addresses"]
    return dict(case=case,n=len(spans),distinct=len(masses),address_mass=float(probs[path]),
                path_surface_mass=masses[surface[path]],best_surface_mass=masses[best],changed=changed,
                before=[start,end],after=list(spans[position]),known=bool(reference),
                original_hit=list(spans[path]) in reference,pooled_hit=list(spans[position]) in reference)


def historical_case(models, source, groups, metadata, token, offset, case, outputs):
    words, = groups_from_png(source)
    replacement = words[:offset] + [token] + words[offset+1:]
    png = as_png(grouped_picture([replacement]))
    assert groups_from_png(png) == [replacement]
    outputs.put(f"{case}/source.png",png)
    rows = {}
    for arm, writer in models.items():
        predicted, decision = writer.answer(raster(png))
        expected = [[token if w == words[offset] else w for w in group] for group in groups[arm]]
        saved = as_png(grouped_picture(predicted))
        assert groups_from_png(saved) == predicted
        outputs.put(f"{case}/{arm}.png",saved)
        before = metadata[arm]["metadata"]
        copies = sum(g.count(token) for g in predicted)
        if arm == "literal" and copies > 1:
            raise AssertionError("Unseen source word duplicated by the literal writer")
        rows[arm] = dict(copies=copies, exact=predicted==expected, same_splice=decision["splice"]==before["splice"],
                         stable=all(decision[k]==before[k] for k in ("triggered","splice","selected_span")),
                         before=before["selected_span"],after=decision["selected_span"],png=digest(saved))
    return dict(case=case, unique_word=digest(words[offset]),offset=offset,arms=rows)


def main(mode):
    receipt = EVIDENCE / (mode+".json")
    if receipt.exists():
        raise FileExistsError(receipt)
    freeze = load(WORK / "prediction_freeze.json")
    for n in ("ledger.json","emissions.zip"):
        check(WORK/n,freeze["files"][n])
    inputs,ledger,exact = [load(WORK/(k+".json")) for k in ("inputs","ledger","exact")]
    models = {a:PicturedSubjectWriter(MODEL,a) for a in ARMS}
    protocol = ROOT / f"references/pictured_subject_{mode}_protocol.md"
    other = {}
    if mode=="historical":
        path=ROOT/"datasets/ilm_etym/glyphs/evobc_oracle.parquet"
        token,ids=oracle_word(path)
        old=load(ROOT/"references/evidence/visual_clause_split/historical_ink.json")
        assert old["new_word"] == digest(token) and old["ids"]==ids
        assert token not in models["literal"].literal.ink.values()
        other=dict(oracle_word=digest(token),ids=ids,source_table=file_hash(path))
    rows=[]
    eligible=triggered=0
    with TemporaryDirectory(dir=WORK) as tmp, ZipFile(WORK/"inputs.zip") as given, ZipFile(WORK/"emissions.zip") as output:
        archive=Path(tmp)/(mode+".zip")
        with ZipFile(archive,"w") as writer:
            actual=Pictures(writer)
            for src,rec,ref in zip(inputs,ledger,exact,strict=True):
                case=src["case"]
                assert case==rec["case"]==ref["case"]
                source=given.read(src["member"])
                assert digest(source)==src["png"]==rec["source_png"]
                words,=groups_from_png(source)
                if mode=="historical" and token in words:
                    raise ValueError("Unseen label collides with an original source run")
                dec=rec["arms"]["pointer"]["metadata"]
                if not dec["triggered"]:
                    continue
                triggered+=1
                groups={}
                for arm, r in rec["arms"].items():
                    raw=output.read(r["member"])
                    assert digest(raw)==r["png"]
                    groups[arm]=groups_from_png(raw)
                if mode=="surface":
                    rows.append(surface_case(models["pointer"],source,groups["pointer"],dec,ref,actual,case))
                else:
                    a,b=dec["selected_span"]
                    counts=Counter(words)
                    at=next((i for i in range(a,b) if counts[words[i]]==1),None)
                    if at is not None:
                        eligible+=1
                        if len(rows)<16:
                            rows.append(historical_case(models,source,groups,rec["arms"],token,at,case,actual))
        target=WORK/archive.name
        archive.replace(target)
        if mode=="surface":
            other.update(repeated=sum(r["distinct"]<r["n"] for r in rows),changed=sum(r["changed"] for r in rows),
                         known=sum(r["known"] for r in rows), known_hits={key:sum(r[key] for r in rows) for key in ("original_hit","pooled_hit")},
                         mean_mass={k:sum(r[k] for r in rows)/len(rows) if rows else None for k in
                                    ("address_mass","path_surface_mass","best_surface_mass")})
        else:
            other.update(eligible=eligible, tested=len(rows),summary={
                a:dict(exact=sum(r["arms"][a]["exact"] for r in rows),same_splice=sum(r["arms"][a]["same_splice"] for r in rows),
                       stable=sum(r["arms"][a]["stable"] for r in rows),repeated=sum(r["arms"][a]["copies"]>=2 for r in rows)) for a in ARMS})
        staged=Path(tmp)/"result.json"
        write_json(staged,dict(protocol=file_hash(protocol), model=file_hash(MODEL/"pointer.npz"),
                    ledger=file_hash(WORK/"ledger.json"),cohort=len(inputs),triggered=triggered,
                    archive=file_hash(target),**other,rows=rows))
        staged.replace(receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("surface","historical"))
    main(parser.parse_args().mode)
