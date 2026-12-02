"""Evaluate every reserved wording on the same fresh entries and source edits."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip, read_strip
from ilm.visual_lm.optical_question import load_router
from scripts.author_evidenced_requests import INTENTS
from scripts.evidenced_origin_data import NARROW, MISSING
from scripts.evaluate_evidenced_origin import INK, programs, assess
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.etym.dictionary_stream import tile
from scripts.prepare_pictured_origin_prose import KEYS, digest
from scripts.train_dictionary_parts import write_json
from scripts.train_optical_question import OUT, WORK, MODELS
from scripts.train_pictured_origin_prose import records
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load


def fresh_pages():
    prior = set()
    for name in ("pictured_origin_prose", "evidenced_origin"):
        prior.update(json.loads((ROOT / f"references/evidence/{name}_v1/panel.json").read_text())["heads"])
    held = records("held")
    used = {r["family"] for r in held if r["head"] in prior}
    pages = []
    counts = Counter()
    for r in held:
        has = bool(r["values"][3])
        if r["family"] not in used and counts[has] < 48:
            used.add(r["family"])
            pages.append((r, counts[has] < 12))
            counts[has] += 1
    assert counts == {False:48, True:48}
    for i, (r, edits) in enumerate(pages):
        vals = list(r["values"])
        variants = {"real":vals}
        if edits:
            other = next(z["values"] for z, _ in pages if z["values"][3] and
                         all(z["values"][j] != vals[j] for j in (0, 1, 3)))
            for field, index in (("term", 0), ("language", 1), ("gloss", 3)):
                v = vals.copy()
                v[index] = "" if index == 3 and vals[3] else other[index]
                variants[field] = v
        for cond, v in variants.items():
            order = sorted([j for j,x in enumerate(v) if x], key=lambda j:digest(r["head"]+str(j)))
            yield dict(index=i, head=r["head"], values=tuple(v), order=order, variant=cond, edits=edits)


def main():
    if (OUT / "result.json").exists():
        raise FileExistsError("Results already exist")
    torch.set_num_threads(2)
    prompts = json.loads((OUT / "questions.json").read_text())
    pages = list(fresh_pages())
    q = [(lang,k,i,s) for lang,group in prompts.items() for k in INTENTS for i,s in enumerate(group[k])]
    writer = load(ROOT / "models/evidenced_origin/supported_narrow.safetensors")
    readers = {a:load_router(MODELS / f"{a}.safetensors") for a in ("quarters","ordered")}
    routed = {a:{s:net.choose(INK(s)) for _,_,_,s in q} for a,(net,_) in readers.items()}
    atlas = writer.atlas.numpy()
    names = {tile(c).tobytes():c for c in sorted({c for r in records("train") for c in r["text"]})}
    chars = [names[v.tobytes()] for v in atlas]
    counters = defaultdict(Counter)
    pairs = defaultdict(list)
    each = defaultdict(Counter)
    examples = {}
    # Reuse identical (pictured page, actual query image) executions across routes.
    real_q = list(dict.fromkeys([s for _,_,_,s in q] + [g[0] for g in NARROW]))
    path = WORK / "raw.zip"
    WORK.mkdir(exist_ok=True, parents=True)
    with ZipFile(path,"w",ZIP_DEFLATED) as archive, gzip.open(WORK / "answers.jsonl.gz","wt") as log:
        for p in pages:
            batch = [dict(p,question=s) for s in real_q]
            actual = {}
            for s,actions in zip(real_q,programs(writer,batch),strict=True):
                parts, words = [], []
                for act in actions:
                    if not act:
                        break
                    if act >= writer.copy_start:
                        val = p["values"][p["order"][act - writer.copy_start]]
                        parts.append(INK(val)); words.append(val)
                    else:
                        parts.append(atlas[act-1:act]); words.append(chars[act-1])
                ink = np.concatenate(parts) if parts else np.empty((0,32,32),np.uint8)
                word = "".join(words)
                assert np.array_equal(ink,INK(word)) if word else not len(ink)
                name = ""
                if len(ink):
                    name = f"{p['index']:03}/{p['variant']}/{real_q.index(s)}.png"
                    file = BytesIO(); strip(ink).save(file,format="PNG"); archive.writestr(name,file.getvalue())
                actual[s] = (word, actions[-1]==0, name)
            for lang,k,i,s in q:
                if p["variant"] != "real" and k != "origin":
                    continue
                for arm in ("direct","oracle",*readers):
                    pred = routed[arm][s] if arm in readers else INTENTS.index(k)
                    word, stop, name = actual[s if arm=="direct" else NARROW[pred][0]]
                    hit = bool(assess(word,stop,p["values"],k,"")["faithful"])
                    if p["variant"]=="real":
                        counters[f"{arm}/{lang}/{k}"].update(n=1,hit=int(hit))
                        each[f"{arm}/{lang}/{k}/{i}"].update(n=1,hit=int(hit))
                    if p["edits"] and k=="origin":
                        pairs[(arm,lang,p["index"],i)].append(hit)
                    row = dict(head=p["head"], values=p["values"], variant=p["variant"],lang=lang,
                               intent=k,query=s,selected=INTENTS[pred] if arm!="direct" else None,
                               arm=arm,actual=word,stopped=stop,score=hit,member=name)
                    log.write(json.dumps(row,ensure_ascii=False)+"\n")
                    key = f"{lang}-{'pass' if hit else 'miss'}"
                    if arm=="ordered" and p["variant"]=="real" and k=="origin" and key not in examples:
                        examples[key]=row
                        dest = MODELS / "examples" / key
                        dest.mkdir(parents=True,exist_ok=True)
                        order=p["order"]
                        pack_page(INK(p["head"]), [INK(KEYS[j]) for j in order],
                                  [INK(p["values"][j]) for j in order]).save(dest/"page.png")
                        strip(INK(s)).save(dest/"question.png")
                        _, keys, values = read_page(dest/"page.png")
                        net,cues=readers[arm]
                        proof,actions=writer.write(cues[net.choose(read_strip(dest/"question.png"))],keys,values)
                        assert np.array_equal(proof,INK(word)) and (actions[-1]==0)==stop
                        if name:
                            (dest/"answer.png").write_bytes(archive.read(name))
    edited=defaultdict(Counter)
    for (arm,lang,idx,i),hits in pairs.items():
        assert len(hits)==4
        edited[arm+"/"+lang].update(n=1,hit=int(all(hits)))
    gates={}
    for arm in ("direct","oracle",*readers):
        gates[arm]=all(counters[f"{arm}/{lang}/{k}"]["hit"] >= (0.9 if k=="origin" else 0.8)*288
                       for lang in prompts for k in INTENTS) and all(edited[f"{arm}/{lang}"]["hit"]>=.8*72 for lang in prompts)
    write_json(OUT/"result.json",dict(cases=dict(counters), edits=dict(edited), gates=gates,
        by_wording=dict(each), routes=routed, heads=[p["head"] for p in pages if p["variant"]=="real"],
        raw_sha256=sha(path), records_sha256=sha(WORK/"answers.jsonl.gz"), examples=examples))
    print(dict(counters), dict(edited),gates,flush=True)

if __name__=="__main__":
    main()
