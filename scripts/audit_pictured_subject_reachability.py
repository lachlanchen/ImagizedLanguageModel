"""Post-hoc target and reviewed-meaning ceilings for the frozen subject-slot experiment."""

import os
if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.evaluate_visual_clause_split import (
    ASSET, ROOT, TUNE, VALID, as_png, grouped_picture, groups_from_png, picture,
    reference_groups, source_rows, tokens,
)

NAME = "pictured_subject_pointer"
EVID = ROOT / "references/evidence" / NAME
PRIVATE = ROOT / "artifacts" / NAME / "eval"
PROTOCOL = ROOT / "references/pictured_subject_reachability_protocol.md"
ARMS = ("literal", "first", "pointer")
PRIORITY = ("different_first_sentence", "incompatible_second_tail_or_length", "unavailable_opening")


def digest(data):
    return sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Frozen hash mismatch: {path}")


def norm(text):
    return " ".join(text.casefold().split())


def verify_membership(cohort, inputs, exact):
    for p in (TUNE, VALID, ASSET):
        checked(p, cohort["inputs"][p.name])
    previous = ROOT / "references/evidence/visual_clause_split/sources.json"
    checked(previous, cohort["prior_sources"])
    old = {r["normalized_sha256"] for r in load(previous)["locators"]}
    excluded = {norm(s) for _,s in source_rows(VALID)} | {norm(s) for s in ASSET.read_text().splitlines()}
    seen, order = set(), []
    for i,s in source_rows(TUNE):
        key = norm(s)
        if (key not in seen and key not in excluded and digest(key.encode()) not in old
                and 8 <= len(s.split()) <= 100):
            seen.add(key)
            order.append((digest(("visual-subject-slot-1|" + key).encode()), i, key, s))
    located = {}
    for rank,i,key,s in sorted(order):
        try:
            ink = tokens(s)
        except ValueError:
            continue
        item = inputs[len(located)]
        loc = dict(case=f"tune/{len(located):03d}", row=i, normalized_sha256=digest(key.encode()),
                   order_sha256=rank, words=len(ink))
        assert loc == cohort["locators"][len(located)] and all(item[k]==v for k,v in loc.items())
        assert item["text"] == s
        located[i] = item
        if len(located)==384:
            break
    assert len(located) == len(inputs) == len(exact) == len(cohort["locators"]) == 384
    families = {i["normalized_sha256"] for i in inputs}
    assert len(families)==384 and families.isdisjoint(old)
    parent = ROOT / "references/evidence/visual_clause_split/fit.json"
    checked(parent, "01786c99b4b76b4547aacf9e19335470fedf26b23687f55a4aba4a64f0321ed2")
    ledger = ROOT / "artifacts/visual_clause_split/training/rows.jsonl.gz"
    checked(ledger,load(parent)["private_training_files"]["rows.jsonl.gz"])
    with gzip.open(ledger,"rt") as f:
        trained = {json.loads(line)["family"] for line in f}
    assert len(trained)==99971 and families.isdisjoint(trained)
    targets, score_by_case = {}, {r["case"]:r for r in exact}
    assert len(score_by_case)==384
    with TUNE.open("rb") as f:
        for i,line in enumerate(f):
            if i not in located:
                continue
            item=located[i]
            source,target = line.rstrip(b"\r\n").split(b"\t",1)
            assert source.decode()==item["text"] and digest(target)==score_by_case[item["case"]]["target_sha256"]
            groups,error=reference_groups(target.decode())
            assert error is None and len(groups)==2
            targets[item["case"]]=groups
    assert len(targets)==384
    return targets


def native(archive, info):
    blob=archive.read(info["member"])
    assert digest(blob)==info["png"]
    groups=groups_from_png(blob)
    assert as_png(grouped_picture(groups))==blob
    return groups


def classify(source, literal, ref, pool, trigger):
    """Enumerate optical alternatives, then independently factor the same equality by tail length."""
    lit = literal==ref
    if not trigger:
        return lit,0,("literal_exact" if lit else "off_trigger_fixed")
    first, second=literal
    tail=second[1:]
    hits=sum(first==ref[0] and source[a:b]+tail==ref[1] for a,b in pool)
    possible=bool(lit or hits)
    width=len(ref[1])-len(tail)
    if first!=ref[0]:
        why=PRIORITY[0]
    elif not 1<=width<=4 or ref[1][width:]!=tail:
        why=PRIORITY[1]
    else:
        opening=ref[1][:width]
        available={tuple(source[a:b]) for a,b in pool if b-a==width}
        assert (tuple(opening) in available)==bool(hits)
        why="literal_exact" if opening==second[:1] else "span_exact" if hits else PRIORITY[2]
    assert possible==(why in ("literal_exact","span_exact"))
    return possible,hits,why


def exact_counts(rows):
    n=len(rows)
    attainable=sum(r["reachable"] for r in rows)
    actual={a:sum(r["exact"][a] for r in rows) for a in ARMS}
    return dict(pages=n,reachable=attainable,unreachable=n-attainable,actual=actual,
                room={a:attainable-k for a,k in actual.items()},
                any_actual_exact=sum(any(r["exact"].values()) for r in rows),
                only_unemitted_alternative=sum(r["reachable"] and not any(r["exact"].values()) for r in rows),
                source_addresses=sum(r["addresses"] for r in rows),
                categories=dict(Counter(r["category"] for r in rows)))


def review_counts(cases, complete, prior):
    actual={a:sum(complete[c][a] for c in cases) for a in ARMS}
    assert actual=={a:prior[a]["complete"] for a in ARMS}
    best=sum(any(complete[c].values()) for c in cases)
    return dict(pages=len(cases),actual=actual,hindsight_complete=best,
                room={a:best-n for a,n in actual.items()},none_complete=len(cases)-best,
                complete_arm_patterns=dict(Counter(
                    "+".join(a for a in ARMS if complete[c][a]) or "none" for c in cases)))


def audit():
    checked(PROTOCOL,"d52c2b2e2e015d297cb71656a4e8f934afbe3e49488c3df4d1d9d5d008511e31")
    checked(EVID/"assessment.json","a59a0fade85cf9658517752bf05cd1d6dd75711b9fc544948e12493828eb23c5")
    assessment=load(EVID/"assessment.json")
    checked(EVID/"emissions.json",assessment["emissions"])
    checked(EVID/"masked_reviews.json",assessment["reviews"])
    emission=load(EVID/"emissions.json")
    checked(EVID/"sources.json",emission["bindings"]["sources"])
    cohort=load(EVID/"sources.json")
    for name,h in emission["files"].items():
        checked(PRIVATE/name,h)
    assert cohort["files"]=={k:emission["files"][k] for k in ("inputs.zip","inputs.json")}
    freeze=load(PRIVATE/"prediction_freeze.json")
    assert all(emission["files"][k]==h for k,h in (freeze["inputs"]|freeze["files"]).items())
    inputs, ledger, exact = [load(PRIVATE/name) for name in ("inputs.json","ledger.json","exact.json")]
    panels=load(PRIVATE/"panels.json")
    masked=load(PRIVATE/"blind.json")
    reviews=load(EVID/"masked_reviews.json")
    targets=verify_membership(cohort,inputs,exact)
    grades={(g["case"],g["id"]):g for g in reviews}
    blind={p["case"]:p for p in masked}
    assert len(grades)==len(reviews) and set(grades)=={(p["case"],rid) for p in masked for rid in p["choices"]}
    assert len(blind)==len(masked)==assessment["unique_sources"] and len(grades)==assessment["unique_outputs"]
    complete, rows={},[]
    triggers={tokens(t)[0] for t in ("He","She","It","They")}
    with ZipFile(PRIVATE/"inputs.zip") as zin,ZipFile(PRIVATE/"emissions.zip") as zout:
        assert zin.namelist()==[r["member"] for r in inputs]
        assert zout.namelist()==[r["arms"][a]["member"] for r in ledger for a in ARMS]
        for inp,out,prior in zip(inputs,ledger,exact,strict=True):
            case=inp["case"]
            assert case==out["case"]==prior["case"] and inp["row"]==out["row"] and inp["png"]==out["source_png"]
            (src,)=native(zin,inp)
            assert src==tokens(inp["text"]) and len(src)==inp["words"]
            replies={a:native(zout,out["arms"][a]) for a in ARMS}
            literal=replies["literal"]
            decision=out["arms"]["literal"]["metadata"]["literal_decision"]
            splice=decision.get("splice")
            if decision["split"]:
                consumed=decision["consumed"]
                assert 0<=splice<=splice+consumed<len(src)
                suffix=src[splice+consumed:]
                assert literal[0][:splice]==src[:splice] and literal[1][-len(suffix):]==suffix
                trigger=len(literal[1])>len(suffix) and literal[1][0] in triggers
            else:
                assert literal==[src]
                trigger=False
            assert trigger==prior["triggered"] and splice==prior["model_splice"]
            pool=[(i,j) for i in range(max(0,splice-32),splice)
                  for j in range(i+1,min(i+4,splice)+1)] if trigger else []
            assert len(pool)==prior["model_pool_count"]
            ref=targets[case]
            actual={}
            for arm,groups in replies.items():
                item=out["arms"][arm]
                md=item["metadata"]
                assert md["triggered"]==trigger and md["splice"]==splice and md["literal_decision"]==decision
                assert len(groups)==item["sentences"] and sum(map(len,groups))==item["words"]
                selected=md["selected_span"]
                if arm=="literal" or not trigger:
                    assert selected is None and groups==literal
                else:
                    a,b=selected
                    assert (a,b) in pool and groups==[literal[0],src[a:b]+literal[1][1:]]
                    if arm=="first":
                        assert [a,b]==[max(0,splice-32),min(splice,max(0,splice-32)+2)]
                actual[arm]=groups==ref
                detail=prior["arms"][arm]
                assert actual[arm]==detail["exact"] and selected==detail["selected_span"]
                assert detail["group_matches"]==[len(groups)==2 and groups[k]==ref[k] for k in range(2)]
                assert item["id"]==digest((NAME+"|"+case+"|"+item["png"]).encode())[:24]
                if case in blind:
                    page=blind[case]
                    assert tokens(page["source"])==src
                    assert [tokens(s) for s in page["choices"][item["id"]]]==groups
                    grade=grades[case,item["id"]]
                    axes=[grade[k] for k in ("grammatical_both","participants","facts")]
                    assert all(type(x) is bool for x in axes)
                    complete.setdefault(case,{})[arm]=all(axes)
            possible,hits,category=classify(src,literal,ref,pool,trigger)
            assert possible or not any(actual.values())
            rows.append(dict(case=case,triggered=trigger,addresses=len(pool),exact=actual,
                             reachable=possible,matching_span_addresses=hits,category=category))
    active=[r for r in rows if r["triggered"]]
    assert panels["unselected"]==[r["case"] for r in rows[:32]]
    assert panels["triggered"]==[r["case"] for r in active[:32]]
    overlap=set(panels["unselected"]) & set(panels["triggered"])
    assert set(complete)==set(panels["unselected"]+panels["triggered"])
    assert overlap==set(assessment["overlap"])==set(panels["overlap"])
    all_pages,triggered=exact_counts(rows),exact_counts(active)
    assert all_pages["actual"]=={a:emission["arms"][a]["exact_two_sentence_match"] for a in ARMS}
    assert triggered["pages"]==panels["triggered_population"]
    assert sum(triggered["categories"].get(c,0) for c in PRIORITY)==triggered["unreachable"]
    reviewed={p:review_counts(panels[p],complete,assessment["panels"][p]) for p in ("unselected","triggered")}
    return dict(status="post-hoc diagnostic on exposed tune sources and frozen collaborator grades",
                protocol=digest(PROTOCOL.read_bytes()),audit_script=digest(Path(__file__).read_bytes()),
                source_receipt=emission["bindings"]["sources"],emission_receipt=assessment["emissions"],
                assessment_receipt=digest((EVID/"assessment.json").read_bytes()),masked_reviews=assessment["reviews"],
                frozen_files=emission["files"],tune_sha256=cohort["inputs"][TUNE.name],
                verification=dict(held_memberships=384,source_pngs=len(inputs),reply_pngs=len(rows)*3,
                                  per_target_hashes=len(targets),primary_exact_flags=len(rows)*3,
                                  reviewed_sources=len(blind),unique_reviewed_choices=len(grades)),
                exact=dict(all=all_pages,triggered=triggered),reviewed=reviewed,review_panel_overlap=len(overlap),
                unreachable_trigger_priority=PRIORITY,cases=rows)


if __name__=="__main__":
    dest=EVID/"reachability.json"
    if dest.exists():
        raise FileExistsError(dest)
    result=audit()
    with dest.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps({k:result[k] for k in ("exact","reviewed","verification")},indent=2))
