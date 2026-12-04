"""Train or freeze the ordered count writer on the two original matched 8B panels."""

import argparse
import gzip
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZIP_STORED

from ilm import definition_count as language
from ilm import derivative_ink as ink
from ilm.pictured_head_analysis import JointReader
from scripts.define_from_head import publish
from scripts.etym import affix_definition_data as data
from scripts.etym import unlisted_head_data as unlisted
from scripts.train_definition_count import bindings, encode, source_image


FULL = data.ROOT / "models/full_definition_count"
OUT = data.PUBLIC.with_name("full_definition_count")
PROTO = data.ROOT / "references/full_count_definition_protocol.md"
ASSESS = data.ROOT / "references/count_writer_matched_assessment_protocol.md"
INTERNAL = data.ROOT / "models/definition_count_writer/fit.json"
INTERNAL_SHA = "e60b0ef915067f88914d6967d842f886116324cb5d815074616cede5e553650d"
PAGES = data.PUBLIC.with_name("unlisted_head_pages")
PAGES_SHA = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"
PANEL = data.PUBLIC.with_name("visual_derivative_assessment") / "reservation.json"
PANEL_SHA = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
AVAIL = unlisted.PUBLIC / "availability.json"
AVAIL_SHA = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"


def train(assessment_sha):
    if FULL.exists():
        raise FileExistsError(FULL)
    data.check(data.sha(ASSESS) == assessment_sha, "Changed matched assessment registration")
    internal = data.read(INTERNAL,INTERNAL_SHA)
    data.check(data.sha(Path(language.__file__)) == internal["bindings"]["ilm/definition_count.py"], "Changed estimator")
    data.read(PANEL,PANEL_SHA)
    data.read(PAGES/"freeze.json",PAGES_SHA)
    data.read(AVAIL,AVAIL_SHA)
    pins = bindings([Path(__file__).resolve(),Path(language.__file__),Path(ink.__file__),PROTO,ASSESS,INTERNAL,
                     data.RECEIPT,data.PUBLIC/"fit.jsonl.gz",PANEL,PAGES/"freeze.json",AVAIL])
    before, cpu = perf_counter(), process_time()
    trainer = language.Trainer()
    del trainer.tables["bag"], trainer.tables["plain"]
    rows = senses = 0
    for row in data.train():
        page = language.Page.read(source_image(row))
        for text in row["definitions"]:
            trainer.observe(page, language.target_words(ink.answer(text)))
            senses += 1
        rows += 1
    with TemporaryDirectory(dir=FULL.parent) as tmp:
        stage = Path(tmp)/"fit"
        stage.mkdir()
        (stage/"ordered.json.gz").write_bytes(trainer.pack("ordered"))
        data.check(rows==7754 and senses==13019 and all(data.sha(data.ROOT/k)==v for k,v in pins.items()),"Wrong full FIT")
        receipt=dict(files={"ordered.json.gz":data.sha(stage/"ordered.json.gz")},bindings=pins,
                     source_rows=rows,senses=senses,word_exposures=trainer.token_count,
                     literal_vocabulary=len(trainer.words),history_tables=len(trainer.tables["ordered"]),
                     elapsed=perf_counter()-before,cpu_seconds=process_time()-cpu,affinity=sorted(os.sched_getaffinity(0)),
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage/"fit.json").write_bytes(encode(receipt))
        language.Model.load(stage,"ordered")
        stage.rename(FULL)
    return data.sha(FULL/"fit.json")


def read_head_page(raw, reader, expected_analysis=None):
    analysis = reader.predict(raw,"joint")
    if expected_analysis is not None:
        data.check(analysis==expected_analysis,"Head analysis differs from source-only seal")
    images,trace = publish(raw,analysis)
    return images.get("page.png"),trace


def emit(model, raw, reader=None, expected=None):
    start, cpu = perf_counter(), process_time()
    page, trace = raw, None
    if reader is not None:
        page,trace = read_head_page(raw,reader,expected["analysis"] if expected else None)
    built = perf_counter()
    if page is None:
        answer = dict(text="",length=0,stop="abstain",status=trace["page_status"],png=ink.answer(""))
    else:
        answer = model.predict(page)
        answer["status"] = "returned"
    seconds, cpu_seconds = perf_counter()-start, process_time()-cpu
    if expected:
        data.check((data.digest(page) if page else None)==expected["page_png"] and
                   trace["base_sense"]==expected["base_sense"] and trace["page_status"]==expected["page_status"],
                   "Reconstructed page differs from original")
    return page, answer, dict(seconds=seconds,cpu_seconds=cpu_seconds,
                              head_and_page_seconds=built-start if reader is not None else None)


def freeze(fit_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    fit=data.read(FULL/"fit.json",fit_sha)
    sources=data.read(PANEL,PANEL_SHA)["cases"]
    pages=data.validate_release(PAGES,PAGES_SHA,{"pages.jsonl.gz","pixels.zip"},{})
    data.read(AVAIL,AVAIL_SHA)
    expected={r["id"]:r for r in data.records(PAGES/"pages.jsonl.gz",pages["files"]["pages.jsonl.gz"])}
    pins=fit["bindings"] | bindings([
        FULL/"fit.json",FULL/"ordered.json.gz",PAGES/"pages.jsonl.gz",PAGES/"pixels.zip",
        unlisted.PUBLIC/"reservation.json",Path(unlisted.__file__),data.ROOT/"scripts/define_from_head.py",
        data.ROOT/"scripts/define_counted_word.py",data.ROOT/"ilm/pictured_head_analysis.py",
        data.ROOT/"ilm/derivative_base_sense.py",data.ROOT/"models/pictured_head_analysis/fit.json",
        data.ROOT/"models/pictured_head_analysis/rules.json.gz",data.ROOT/"data/raw/visual_action_semantics/wordnet.zip",
        data.PUBLIC/"dev.sources.jsonl.gz",data.PUBLIC/"test.sources.jsonl.gz"])
    pins.update(pages["bindings"])
    start, cpu=perf_counter(),process_time()
    model=language.Model.load(FULL,"ordered")
    count_restore=perf_counter()-start
    t=perf_counter()
    reader=JointReader.load()
    head_restore=perf_counter()-t
    metrics=[]
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/"release"
        stage.mkdir()
        for task in ("four_field","unlisted"):
            rows,pixels=[],{}
            for split in data.SPLITS:
                if task=="four_field":
                    inputs=list(data.inputs(split))
                    cases=[]
                    for case in sources[split]:
                        src=inputs[case["ordinal"]]
                        data.check(all(src[k]==case[k] for k in ("source","group","id")),"Four-field case changed")
                        cases.append((case,source_image(src)))
                else:
                    cases=[(case,case["png"]) for case in unlisted.inputs(split)]
                data.check(len(cases)==24,"Wrong split size")
                for case,raw in cases:
                    key=data.digest(raw)
                    data.check(key==case["source"],"Wrong recipient PNG")
                    if task=="unlisted":
                        ref=expected[case["id"]]
                        data.check(key==ref["head_png"] and ref["group"]==case["group"],"Different head")
                        page,answer,timing=emit(model,raw,reader,ref)
                    else:
                        page,answer,timing=emit(model,raw)
                    pixels[key]=raw
                    page_key=data.digest(page) if page else None
                    if page:
                        pixels[page_key]=page
                    out=answer.pop("png")
                    out_key=data.digest(out)
                    pixels[out_key]=out
                    data.check(ink.read_answer(out)==answer["text"],"Different answer ink")
                    meta={k:case[k] for k in ("id","group","ordinal")}
                    rows.append(dict(**meta,split=split,source=key,input_page=page_key,
                                     arms={"count":dict(**answer,png=out_key)},**timing))
                    metrics.append(dict(id=case["id"],task=task,split=split,**timing))
            (stage/(task+".emissions.jsonl.gz")).write_bytes(gzip.compress(b"".join(map(encode,rows)),mtime=0))
            with ZipFile(stage/(task+".pixels.zip"),"w",ZIP_STORED) as z:
                for key,png in pixels.items():
                    z.writestr(key+".png",png)
        cost=dict(count_restore_seconds=count_restore,head_restore_seconds=head_restore,cases=metrics,
                  cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,affinity=sorted(os.sched_getaffinity(0)),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage/"cost.json").write_bytes(encode(cost))
        data.check(all(data.sha(data.ROOT/k)==v for k,v in pins.items()),"A source binding changed")
        seal=dict(files={p.name:data.sha(p) for p in stage.iterdir()},bindings=pins,
                  order="DEV then TEST, original panel order",tasks={"four_field":48,"unlisted":48})
        (stage/"freeze.json").write_bytes(encode(seal))
        stage.rename(OUT)
    return data.sha(OUT/"freeze.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("fit").add_argument("--assessment-sha",required=True)
    sub.add_parser("freeze").add_argument("--fit-sha",required=True)
    args=p.parse_args()
    print(train(args.assessment_sha) if args.command=="fit" else freeze(args.fit_sha),flush=True)
