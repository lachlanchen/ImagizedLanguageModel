"""Prepare frozen source/contrast pages, run final CPU writers, and score masked reviews.

Run python -m scripts.evaluate_grounded_ink prepare|run|score. Inputs are sealed
before generating any answer. Blind choices expose verified text or original
pixels. Stopping and truncation come from the separate execution ledger.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[var] = "1"

from scripts import evaluate_visual_boundary_origins as prior
from scripts.evaluate_visual_clause_split import (
    Readback, as_png, check, digest, file_hash, load, picture, raster, read_runs, tokens, write_json,
)
from scripts.natural_reason_data import QUESTION, ROOT, page

WORK = ROOT / "artifacts/grounded_ink_eval"
EVIDENCE = ROOT / "references/evidence/grounded_ink_eval"
PROTOCOL = ROOT / "references/grounded_ink_writer_protocol.md"
PREVIOUS = prior.PUBLIC / "sources.json"
TRAIN_PAGES = prior.DATA / "origin_sentences/pages.json"
TRAIN_REVIEWS = TRAIN_PAGES.with_name("reviews.json")
WIKI_TRAIN = prior.WORK / "training_pairs.json"
QUALIFICATION = prior.DATA / "origin_revisions/qualification.json"
PINS = {
    **prior.PINS,
    PROTOCOL: "55f6db523de453517ebd904b27385c7729ea27c678fe8c26a43077c204d4a397",
    PREVIOUS: "a42f70a77f5338476d3c9a9b175b14261bbbfd04e3c72a6043665daa0ca2e965",
    TRAIN_PAGES: "e8d862ae908ffc4f6bba8e73cf31d300bf719821dcb98b06d1440aefcfbfda88",
    TRAIN_REVIEWS: "5420ea56e18dacbd5ebb7b649a53934f586e75f56e317eb1b9b97abb09b85a9b",
    WIKI_TRAIN: "67768033ef033d320865a4cb0c817ecc7e0d0cbbf0d398a8deacf272d9932ebf",
    QUALIFICATION: "e5fed00a3922dad4caba2a463a96507ea38230c66ad8927611b6ed868878f6e6",
}
ARMS = ("reader","ordinary","witnessed")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def normalized_sha(s):
    return prior.text_sha(prior.norm(s))


def training_exclusions():
    pages, reviews = load(TRAIN_PAGES), load(TRAIN_REVIEWS)
    heads = {normalized_sha(r["head"]) for r in pages}
    paragraphs = {normalized_sha(r["source"]) for r in pages}
    accepted = 0
    for row, review in zip(pages, reviews, strict=True):
        require((row["index"],row["source_sha"]) == (review["index"],review["source_sha"]), "Training ID drift")
        if review["reviewer_accepted"]:
            accepted += 1
            paragraphs.update(normalized_sha(t) for t in [*review["sentences"]," ".join(review["sentences"])])
    wiki = 0
    for row, grade in zip(load(WIKI_TRAIN),load(QUALIFICATION)["rows"],strict=True):
        require(row["order"] == grade["order"], "WikiSplit training ID drift")
        if grade["admitted"]:
            wiki += 1
            paragraphs.update(normalized_sha(t) for t in [row["source"],*row["target"]," ".join(row["target"])])
    require((len(pages),accepted,wiki) == (48,46,12), "Unexpected supervised training cohort")
    return heads, paragraphs


def select():
    for p,h in PINS.items():
        check(p,h)
    old = load(PREVIOUS)["source_roster"]
    with prior.LOCATORS.open() as f:
        locs = [(normalized_sha(r["head"]),r["source_sha"]) for r in map(json.loads,f)]
    require(len(locs)==826,"Old reason exclusion set changed")
    old_heads, raw_hashes = map(set,zip(*locs))
    wiki, n_wiki = prior.wiki_exclusions()
    tr_heads,tr_paras = training_exclusions()
    found,normalized_old,candidates = set(),set(),[]
    with gzip.open(prior.SHARD,"rt",encoding="utf-8") as f:
        for idx,r in enumerate(map(json.loads,f)):
            head,source = r["word"],r["text"]
            raw = prior.text_sha(source)
            if raw in raw_hashes:
                found.add(raw)
                normalized_old.add(normalized_sha(source))
            if 15<=len(source.split())<=80 and prior.MARK.search(" ".join(source.split())):
                nh,ns = prior.norm(head),prior.norm(source)
                order = prior.text_sha(prior.PREFIX+nh+"\n"+ns)
                candidates.append((order,idx,dict(head=head,source=source,sense=r.get("etymology_number"),
                    release_row=idx,source_sha256=raw,normalized_head_sha256=prior.text_sha(nh),
                    normalized_source_sha256=prior.text_sha(ns),order_sha256=order)))
    require(found==raw_hashes,"Unresolved old reason exclusion")
    seen, seen_paras = set(), {r["normalized_source_sha256"] for r in old}
    require(len(seen_paras)==48,"Previous cohort contains duplicate paragraphs")
    fresh,skips = [],Counter()
    for order,idx,r in sorted(candidates,key=lambda t:t[:2]):
        h,s = r["normalized_head_sha256"],r["normalized_source_sha256"]
        if h in old_heads or s in normalized_old or s in wiki or h in seen or not prior.norm(r["head"]):
            continue
        if not all(prior.visible(c) for c in set(r["head"]+r["source"]) if not c.isspace()):
            continue
        seen.add(h)
        rank=len(seen)
        if rank<=48:
            o=old[rank-1]
            require(all(r[k]==o[k] for k in r if k!="source"), f"Old roster differs at {rank}")
            continue
        if s in seen_paras:
            skips["repeated_paragraph"]+=1
            continue
        if h in tr_heads or s in tr_paras or h in tr_paras or s in tr_heads:
            skips["supervised_overlap"]+=1
            continue
        fresh.append(dict(**r, previous_selector_rank=rank, index=len(fresh)))
        seen_paras.add(s)
        if len(fresh)==16:
            break
    require(len(fresh)==16,"Not enough fresh families")
    return fresh,dict(old_reason_records=len(locs),prior_pages_reproduced=48,wiki_fit_sources_checked=n_wiki,
                      supervised_dictionary_pages=48,supervised_accepted_dictionary=46,supervised_accepted_wiki=12,
                      skipped_after_first_48=dict(skips))

# Each intervention changes one origin detail. The Taiwan substitution also
# updates the repeated mention in the explanation of the earlier term.
EDITS = [
    ("-caine", "because cocaine was formerly used", "possibly because cocaine was formerly used",
     "The entry gives cocaine’s former use as a local anaesthetic as the reason for extracting the suffix.",
     "The entry presents that anaesthetic use as only a possible reason for extracting the suffix."),
    ("char", "Unknown, perhaps from Celtic", "Probably from Celtic",
     "The origin is unknown. Celtic and Middle Low German are both possibilities, with no preference stated.",
     "The entry favors a Celtic origin as probable, while the Middle Low German derivation remains possible."),
    ("F50", "it measures approximately 50 feet on the waterline", "its mast is approximately 50 feet tall",
     "Fifty refers to the approximate length on the waterline.",
     "Fifty refers to the approximate height of the mast."),
    ("Thomson", "Many with the name MacTavish changed their name", "Many with the name MacThomas changed their name",
     "The entry identifies MacTavish bearers as adopting Thomson and Thompson after Culloden.",
     "The entry identifies MacThomas bearers as adopting Thomson and Thompson after Culloden. The separate MacTamhais derivation stays in the entry."),
    ("a posteriori", "the work of Immanuel Kant", "the work of John Stuart Mill",
     "The entry links popularization from the nineteenth century to Immanuel Kant’s work.",
     "The entry links popularization from the nineteenth century to John Stuart Mill’s work."),
    ("miquelet", "a Miquel or Miquelot de Prades", "Miquel de Cardona",
     "The alleged namesake is a captain called Miquel or Miquelot de Prades.",
     "The alleged namesake is a captain called Miquel de Cardona. The attribution is still tentative."),
    ("Korea Passing", '"Japan passing", coined when US president Bill Clinton visited China without visiting Japan',
     '"Taiwan passing", coined when US president Bill Clinton visited China without visiting Taiwan',
     "The precursor is Japan passing, about a visit to China that bypassed Japan.",
     "The precursor is Taiwan passing, about a visit to China that bypassed Taiwan."),
    ("lipa", "linden flowers and leaves", "a linden branch with fruit",
     "The design that motivated the name shows linden flowers and leaves.",
     "The design that motivated the name shows a linden branch with fruit."),
]


def verified(name):
    receipt = load(EVIDENCE/name)
    check(PROTOCOL,receipt["protocol_sha256"])
    for rel,h in receipt["files"].items():
        check(WORK/rel,h)
    return receipt


def publish(stage, name, receipt):
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    receipt["protocol_sha256"] = PINS[PROTOCOL]
    receipt["files"] = {p.relative_to(stage).as_posix():file_hash(p) for p in files}
    # Previously installed files from an interrupted publication must match.
    for p in files:
        dest = WORK/p.relative_to(stage)
        if dest.exists():
            check(dest,receipt["files"][p.relative_to(stage).as_posix()])
    for p in files:
        dest = WORK/p.relative_to(stage)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            p.replace(dest)
    marker=stage/name
    write_json(marker,receipt)
    marker.replace(EVIDENCE/name)
    return verified(name)


@contextmanager
def transaction():
    WORK.mkdir(parents=True,exist_ok=True)
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    fd=os.open(WORK,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with TemporaryDirectory(dir=WORK) as tmp:
            yield Path(tmp)
    finally:
        os.close(fd)


def prepare(stage):
    if (EVIDENCE/"inputs.json").exists():
        return verified("inputs.json")
    rows,counts=select()
    old=load(PREVIOUS)
    inputs=stage/"inputs"
    inputs.mkdir()
    q=as_png(picture(tokens(QUESTION)))
    require(digest(q)==old["question_sha256"] and prior.read_answer(q)==[tokens(QUESTION)],
            "Question pixels differ from the original dictionary task")
    (inputs/"question.png").write_bytes(q)
    pages,interventions=[],[]
    for row in rows:
        i=row["index"]
        versions=[("natural",row["source"],None)]
        if i<len(EDITS):
            head,before,after,original_fact,edited_fact=EDITS[i]
            require(row["head"]==head and row["source"].count(before)==1,"Intervention does not match source")
            alt=row["source"].replace(before,after,1)
            require(alt!=row["source"] and all(prior.visible(c) for c in alt if not c.isspace()),"Unrenderable edit")
            versions[0]=("natural",row["source"],original_fact)
            versions.append(("hypothetical",alt,edited_fact))
            interventions.append(dict(index=i,head=head,feasible=True,old=before,new=after,
                start=row["source"].index(before),end=row["source"].index(before)+len(before),
                original_sha256=row["source_sha256"],edited_sha256=prior.text_sha(alt),
                original_fact=original_fact,edited_fact=edited_fact))
        for version,source,fact in versions:
            case=f"{i:02d}/{version}"
            name=f"inputs/{case}.png"
            data=dict(case=case,index=i,version=version,head=row["head"],sense=row["sense"],
                source=source,source_sha256=prior.text_sha(source),original_sha256=row["source_sha256"],
                release_row=row["release_row"],previous_selector_rank=row["previous_selector_rank"],
                order_sha256=row["order_sha256"],expected_change_fact=fact,member=name)
            blob=as_png(page(data))
            prior.check_page(blob,data)
            dest=stage/name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(blob)
            data["page_sha256"]=digest(blob)
            pages.append(data)
    require(len(pages)==24 and len(interventions)==8 and
            len({normalized_sha(r["source"]) for r in pages})==24 and
            len({r["page_sha256"] for r in pages})==24,"Page coverage mismatch")
    write_json(inputs/"pages.json",pages)
    write_json(inputs/"interventions.json",interventions)
    receipt=dict(natural=16,hypothetical=8,pairs=8,counts=counts,
        version="grounded-ink-evaluation-inputs-1",selection_salt=prior.PREFIX,
        original_ranks=[r["previous_selector_rank"] for r in rows],
        pins={p.relative_to(ROOT).as_posix():h for p,h in PINS.items()},generation_script_at_seal=file_hash(Path(__file__)),
        original_release=old["release"],question=QUESTION,question_member="inputs/question.png",
        question_sha256=digest(q),source_page_manifest="inputs/pages.json",interventions="inputs/interventions.json",
        intervention_offsets="Half-open Unicode character offsets in the original unnormalized paragraph.",
        labeling="Hypothetical status is recorded outside the pictured entry. All three arms see the same page and question.")
    return publish(stage,"inputs.json",receipt)

FIT = ROOT/"references/evidence/grounded_ink_writer/fit.json"
MODELS = ROOT/"models/grounded_ink_writer"
READER = ROOT/"models/visual_reason_passage/contextual.npz"
READER_SHA = "c943f3f56e55b50e84f2b06384372addc5fd19637cf5eeb086a8cae384c54e06"
ATLAS = ROOT/"models/paired_reason_revision/atlas.zip"
ATLAS_SHA = "13e1dcb9c5134df6156546d00d90f8eee9e94b1bfb42b995315ad6ed3f8c6d60"
FIELDS = ("grounded","grammatical_both","extraneous","change_correct")


def observe_png(blob, emitted):
    """Read every archived row independently, including empty rows at any position."""
    rows = read_runs(raster(blob))
    expected=[]
    for index, group in enumerate(emitted):
        if index:
            expected.append([])
        if group:
            expected.extend(read_runs(picture(group)))
    require(rows==(expected or [[]]),"Rendered PNG lost ink or a structural break")
    if not any(rows):
        return []
    groups=[[]]
    for row in rows:
        if row:
            groups[-1].extend(row)
        else:
            groups.append([])
    require(groups==emitted,"Native sentence groups changed in raster readback")
    return groups


def read_choice(blob, emitted, source, decoder, render):
    groups=observe_png(blob,emitted)
    # A completely blank raster still retains its measured row geometry in the PNG.
    if not groups:
        return [],True
    try:
        lines=decoder.decode(groups,source)
    except ValueError:
        # An ambiguous/unlabelled shape is graded from the original arm-masked
        # image; never substitute a likely character to make an answer readable.
        return None,False
    require(as_png(render([tokens(s) for s in lines]))==blob,"Spelling readback failed pixel replay")
    return lines,True


def input_readback(row, source_blob, qblob, decoder):
    prior.check_page(source_blob,row)
    rows=read_runs(raster(source_blob))
    local=row["head"]+" "+row["source"]
    labels=decoder.decode([rows[0],sum(rows[1:],[])],local)
    require(labels==[" ".join(row[k].split()) for k in ("head","source")], "Whole-page spelling mismatch")
    require(decoder.decode(prior.read_answer(qblob),QUESTION)==[QUESTION],"Question readback mismatch")
    return labels


def write_blob(path, blob):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(blob)


def classify_stop(arm, meta):
    require(type(meta.get("stopped")) is bool,"A stopping decision is missing")
    capped=not meta["stopped"]
    if "trace" in meta:
        trace=meta["trace"]
        require(isinstance(trace,list) and bool(trace),"Invalid action trace")
        require((trace[-1]=="stop")==meta["stopped"] and "stop" not in trace[:-1],"Stop/trace disagreement")
        if "steps" in meta:
            require(meta["steps"]==len(trace),"Step count/trace disagreement")
    return ("extractive_span_end" if arm=="reader" else "answer_length_cap" if capped else "learned_stop")


def run(stage):
    from ilm.visual_lm.grounded_ink import load_writer, render_answer
    from ilm.visual_lm.reason_passage import PassageReader
    import torch

    inputs=verified("inputs.json")
    input_seal=file_hash(EVIDENCE/"inputs.json")
    if (EVIDENCE/"emissions.json").exists():
        receipt=verified("emissions.json")
        require(receipt["input_seal"]==input_seal,"Input seal mismatch")
        return receipt
    require(FIT.is_file(),"Waiting for the final two-arm fit receipt")
    fit=load(FIT)
    check(READER,READER_SHA)
    check(ATLAS,ATLAS_SHA)
    # Bind both final checkpoints to the fitting owner's receipt before inference.
    weights={arm:file_hash(MODELS/(arm+".safetensors")) for arm in ARMS[1:]}
    require(fit["status"]=="complete" and fit["protocol"]==PINS[PROTOCOL],"Fit is not sealed for this protocol")
    for arm,h in weights.items():
        fitted=fit["arms"][arm]
        require(fitted["weights"]==h and len(fitted["epochs"])==24 and fitted["examples"]==1392
                and fitted["updates"]==360, f"Incomplete or mismatched final {arm} fit")
    check(ROOT/"ilm/visual_lm/grounded_ink.py",fit["source_files"]["ilm/visual_lm/grounded_ink.py"])
    weights["reader"]=READER_SHA
    bindings={str(p.relative_to(ROOT)):file_hash(p) for p in
              (FIT,ROOT/"ilm/visual_lm/grounded_ink.py",ROOT/"ilm/visual_lm/reason_passage.py",ATLAS)}
    torch.set_num_threads(1)
    torch.manual_seed(261229)
    reader=PassageReader(READER)
    writers={arm:load_writer(arm) for arm in ARMS[1:]}
    rows=load(WORK/inputs["source_page_manifest"])
    qblob=(WORK/inputs["question_member"]).read_bytes()
    decoder=Readback([{"text":r["head"]+" "+r["source"]} for r in rows]+[{"text":QUESTION}])
    masked,ledger,ids=[],[],set()
    for row in rows:
        case=row["case"]
        mc=prior.text_sha("grounded-ink-mask-page-1|"+case+"|"+row["page_sha256"])[:16]
        src=(WORK/row["member"]).read_bytes()
        head,source=input_readback(row,src,qblob,decoder)
        arms,choices={},{}
        for arm in ARMS:
            pg,q=raster(src),raster(qblob)
            if arm=="reader":
                chosen,(lo,hi)=reader.answer(pg,q)
                require(chosen==sum(read_runs(pg)[1:],[])[lo:hi+1],"Reader span mismatch")
                emitted=[chosen]
                meta=dict(stopped=True,source_span_inclusive=[int(lo),int(hi)])
            else:
                with torch.inference_mode():
                    emitted,meta=writers[arm].answer(pg,q)
            require(isinstance(emitted,list) and all(isinstance(g,list) and
                    all(isinstance(w,bytes) and len(w)>0 and len(w)%1024==0 for w in g) for g in emitted),
                    "Unaligned writer output")
            kind=classify_stop(arm,meta)
            if "trace" in meta:
                require(meta["trace"].count("break")==len(emitted)-1 and
                        sum(t not in ("break","stop") for t in meta["trace"])==sum(map(len,emitted)),
                        "Trace does not account for all emitted words or breaks")
            blob=as_png(render_answer(emitted))
            sha=digest(blob)
            lines,verified_text=read_choice(blob,emitted,head+" "+source+" "+QUESTION,decoder,render_answer)
            ident=prior.text_sha("grounded-ink-mask-choice-1|"+mc+"|"+sha)[:20]
            dest=f"outputs/{case}/{arm}.png"
            write_blob(stage/dest,blob)
            maskpath=f"masked_pngs/{ident}.png"
            view=dict(readback=lines,png=maskpath,sha256=sha,verified_text=verified_text)
            if ident in choices:
                require(choices[ident]==view,"Masked choice collision")
            else:
                require(ident not in ids,"Choice shared across different pages")
                ids.add(ident)
                (stage/maskpath).parent.mkdir(exist_ok=True)
                os.link(stage/dest,stage/maskpath)
                choices[ident]=view
            arms[arm]=dict(id=ident,png=dest,sha256=sha,stop_kind=kind,stopped=meta["stopped"],
                           group_lengths=[len(g) for g in emitted],readback=lines,metadata=meta)
        ledger.append(dict(case=case,masked_case=mc,index=row["index"],version=row["version"],
                           source_png=row["page_sha256"],arms=arms))
        masked.append(dict(case=mc,version=row["version"],head=head,source=source,source_png=row["member"],
                           question=QUESTION,question_png=inputs["question_member"],
                           expected_change_fact=row["expected_change_fact"],choices=dict(sorted(choices.items()))))
    masked.sort(key=lambda r:r["case"])
    require(len(ledger)==24 and len({r["case"] for r in masked})==24,"Wrong scheduled panel")
    write_json(stage/"grading.json",dict(
        panel="blind.json in its stored zero-based order. Grade every distinct choice on your assigned rows.",
        outputs={"even":"grade_even.json","odd":"grade_odd.json"},
        schema={"case":"opaque case string","id":"opaque choice ID","grounded":"bool",
                "grammatical_both":"bool","extraneous":"bool","change_correct":"bool for paired pages, null otherwise",
                "note":"brief, specific reason"},
        instructions=[
            "Treat each supplied page as true, including hypothetical pages. Read the actual output in order.",
            "Grounded requires the correct origin or sense with its participants, scope and material qualification.",
            "Grammatical_both requires two independently grammatical sentences that together express the explanation.",
            "Extraneous means an unsupported or irrelevant claim, not harmless source context relevant to the origin.",
            "For paired pages, change_correct requires the specific version's focus fact, including qualification. Do not give credit for a vague answer compatible with either version.",
            "Each blank answer earns false on all three content/form/focus credits. Judge visible repetitions as written.",
            "If verified_text is false, read the linked masked PNG. Each group in a verified readback is verbatim and may be empty. Stop and search caps are joined from execution metadata after review."
        ]))
    write_json(stage/"ledger.json",ledger)
    write_json(stage/"blind.json",masked)
    require(all(file_hash(stage/c["png"])==c["sha256"] for r in masked for c in r["choices"].values()),
            "Masked answer path/hash mismatch")
    for path,h in bindings.items():
        check(ROOT/path,h)
    for arm in ARMS[1:]:
        check(MODELS/(arm+".safetensors"),weights[arm])
    receipt=dict(input_seal=input_seal,arms=ARMS,bindings=bindings,weights_sha256=weights,
                 evaluation_script=file_hash(Path(__file__)),pages=24,scheduled_outputs=72,
                 distinct_masked_choices=len(ids),pixel_only_choices=sum(not c["verified_text"]
                     for r in masked for c in r["choices"].values()),device="cpu",threads=torch.get_num_threads(),
                 reader_stop_convention="A finite selected span terminates by construction, without a learned stop.",
                 mask="One opaque choice per distinct PNG per source, sorted choice IDs and independently ordered case IDs. Stopping is joined after grading.",
                 blind_sha256=file_hash(stage/"blind.json"))
    return publish(stage,"emissions.json",receipt)


def load_grades(masked):
    """Accept one combined local grade list or the two disjoint blind-index halves."""
    combined=WORK/"grades.json"
    inputs=[(combined,masked)] if combined.exists() else [
        (WORK/"grade_even.json",masked[::2]),(WORK/"grade_odd.json",masked[1::2])]
    grades,hashes={},{}
    for path,panel in inputs:
        rows=load(path)
        wanted={(r["case"],k) for r in panel for k in r["choices"]}
        require(len(rows)==len(wanted) and {(r["case"],r["id"]) for r in rows}==wanted,
                f"Missing, extra, or duplicated grade in {path.name}")
        by_case={r["case"]:r for r in panel}
        for g in rows:
            page_record=by_case[g["case"]]
            require(all(type(g[f]) is bool for f in FIELDS[:3]) and isinstance(g["note"],str)
                    and bool(g["note"].strip()),"Missing grade or specific reason")
            if page_record["expected_change_fact"] is not None:
                require(type(g["change_correct"]) is bool,"Paired focus requires a boolean")
            else:
                require(g.get("change_correct") is None,"Unpaired focus must be null or absent")
            grades[g["case"],g["id"]]=g
        hashes[path.name]=file_hash(path)
    return grades,hashes


def score(stage):
    seal=verified("inputs.json")
    emitted=verified("emissions.json")
    require(emitted["input_seal"]==file_hash(EVIDENCE/"inputs.json"),"Emissions/input seal disagreement")
    blind=load(WORK/"blind.json")
    ledger=load(WORK/"ledger.json")
    votes,hashes=load_grades(blind)
    if (EVIDENCE/"assessment.json").exists():
        out=verified("assessment.json")
        require(hashes==out["grade_sha256"] and out["emissions_sha256"]==file_hash(EVIDENCE/"emissions.json"),
                "Frozen assessment uses another generation or grading file")
        return out
    masked={r["case"]:r for r in blind}
    expected={(r["case"],r["index"],r["version"]) for r in load(WORK/seal["source_page_manifest"])}
    require(len(blind)==len(ledger)==len(expected)==24 and
            {(r["case"],r["index"],r["version"]) for r in ledger}==expected,"Scheduled case mismatch")
    fields=("grounded","grammatical_both","extraneous","stopped","answer_length_caps","complete",
            "preserved","spelling_depth_caps","blank","repeated_word_occurrences","extra_empty_groups")
    totals={a:{v:Counter(dict.fromkeys(("scheduled",*fields),0)) for v in ("natural","hypothetical")} for a in ARMS}
    cases={}
    for row in ledger:
        mc=row["masked_case"]
        panel=masked[mc]
        require(set(row["arms"])==set(ARMS) and {a["id"] for a in row["arms"].values()}==set(panel["choices"]),
                "Masked choices differ from the emission ledger")
        cases[row["case"]]={}
        for arm in ARMS:
            answer=row["arms"][arm]
            c=panel["choices"][answer["id"]]
            raw=(WORK/answer["png"]).read_bytes()
            require(digest(raw)==answer["sha256"]==c["sha256"] and c["readback"]==answer["readback"],
                    "Masked readback/ledger mismatch")
            g=votes[mc,answer["id"]]
            ink=[w for line in read_runs(raster(raw)) for w in line]
            require(ink or not any(g.get(f) for f in ("grounded","grammatical_both","change_correct")),
                    "Blank answer credited")
            origin=g["grounded"] and not g["extraneous"]
            complete=origin and g["grammatical_both"] and answer["stopped"] and bool(ink)
            focus=g.get("change_correct")
            rec=dict(grounded=g["grounded"],grammatical_both=g["grammatical_both"],extraneous=g["extraneous"],
                     change_correct=focus,stopped=answer["stopped"],answer_length_caps=answer["stop_kind"]=="answer_length_cap",
                     complete=complete,preserved=bool(origin and focus),blank=not ink,
                     spelling_depth_caps=answer["metadata"].get("spelling_depth_caps",0),
                     repeated_word_occurrences=len(ink)-len(set(ink)),
                     extra_empty_groups=answer["group_lengths"].count(0))
            cases[row["case"]][arm]=dict(id=answer["id"],**rec)
            t=totals[arm][row["version"]]
            t["scheduled"]+=1
            t.update({k:int(rec[k]) for k in fields})
    pairs={}
    for arm in ARMS:
        per_pair=[]
        for i in range(8):
            n=cases[f"{i:02d}/natural"][arm]
            h=cases[f"{i:02d}/hypothetical"][arm]
            new=next(r for r in ledger if r["case"]==f"{i:02d}/hypothetical")["arms"][arm]["sha256"]
            old=next(r for r in ledger if r["case"]==f"{i:02d}/natural")["arms"][arm]["sha256"]
            both=n["preserved"] and h["preserved"]
            per_pair.append(dict(index=i,changed_png=old!=new,both_statements=both,
                                 both_stopped=both and n["stopped"] and h["stopped"],
                                 both_complete=both and n["complete"] and h["complete"]))
        pairs[arm]=dict(scheduled=8,**{k:sum(r[k] for r in per_pair) for k in
                          ("changed_png","both_statements","both_stopped","both_complete")},cases=per_pair)
        require([totals[arm][k]["scheduled"] for k in ("natural","hypothetical")]==[16,8],"Bad denominators")
    success=totals["witnessed"]["natural"]["complete"]
    out=dict(input_seal=file_hash(EVIDENCE/"inputs.json"),emissions_sha256=file_hash(EVIDENCE/"emissions.json"),
             blind_sha256=emitted["blind_sha256"],grade_sha256=hashes,counts=totals,pairs=pairs,cases=cases,
             qualified=success>=4 and all(success>totals[a]["natural"]["complete"] for a in ("reader","ordinary"))
                       and pairs["witnessed"]["both_statements"]>=3,
             complete_rule="Grounded, two grammatical explanatory sentences, no extraneous claim, nonblank, stopped.",
             pair_rule="Both versions grounded, with their own changed fact faithfully expressed and no extraneous claim. Also report both stopped and both complete.",
             repeated_word_occurrences="Count all emitted word occurrences beyond the first identical bitmap on that page; includes legitimate repetitions.")
    return publish(stage,"assessment.json",out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","run","score"])
    args=parser.parse_args()
    with transaction() as stage:
        r={"prepare":prepare,"run":run,"score":score}[args.phase](stage)
        print(json.dumps({k:r[k] for k in ("natural","hypothetical","pairs","scheduled_outputs",
                         "distinct_masked_choices","pixel_only_choices","blind_sha256","qualified") if k in r}))


if __name__=="__main__":
    main()
