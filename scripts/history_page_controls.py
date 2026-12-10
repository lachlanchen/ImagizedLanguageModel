"""Replay the calibrated writer, check the stopped caption and join addressable book evidence."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
from zipfile import ZipFile

from bs4 import BeautifulSoup
import fitz
import numpy as np
import torch

from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.audit_sourced_history import physical_reference
from scripts.evaluate_sourced_history import member_blob, page
from scripts.history_wikipedia_sources import CACHE, OUT, ROOT, write
from scripts.train_sourced_history import DB, STAGES, pixels, rows, values
from scripts.write_character_history import lookup_page
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load


@lru_cache(maxsize=1)
def deployed():
    folder = ROOT/"models/page_inventory"
    weights = folder/"inventory.safetensors"
    bank = folder/"pictured_cues.npz"
    config = json.loads((folder/"inventory-cues.json").read_text())
    for key, path in [("weights",weights),("bank",bank)]:
        if sha256(path.read_bytes()).hexdigest() != config[key]:
            raise ValueError("Calibration asset mismatch")
    router = PicturedCues(bank)
    return load(weights), router, router.select(config["indices"]), config["weights"]


def record(head):
    _, info = lookup_page(head,None,DB)
    return next(r for r in rows(headword=info["headword"]) if r["entry"]==info["entry"])


def reply(head, entry, question, expected_kind="full", language="zh"):
    writer, router, cues, weight = deployed()
    sheet = member_blob(page(entry["head"],values(entry)))
    _, keys, vals = read_page(BytesIO(sheet))
    cue, _ = router.locate(pixels(question))
    with torch.inference_mode():
        answer, trace = writer.write(cues[cue],keys,vals)
    target, order = physical_reference(language,expected_kind,entry["forms"],entry["gloss"])
    stopped = trace[-1]==0
    output = member_blob(strip(answer)) if len(answer) else b""
    return dict(head=head, entry=entry["entry"], cue=int(cue), weight=weight,
                stages=order, exact=bool(stopped and np.array_equal(answer,target)),
                stopped=bool(stopped), actions=[int(x) for x in trace],
                answer_sha256=sha256(output).hexdigest(), page_sha256=sha256(sheet).hexdigest()), sheet, output


def book_index(heads, forms):
    shelf = ROOT/"data/etym/private/reference_shelf"
    manifest = json.loads((ROOT/"datasets/ilm_etym/reference_shelf_counts.json").read_text())
    evidence = {h:dict(epub=[], illustrated=[], ocr_pages={}) for h in heads}
    def original(key):
        info = manifest[key]
        path = Path.home()/"Downloads"/info["title"]
        if sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
            raise ValueError("Book edition does not match: "+key)
        return path
    with ZipFile(original("oracle-epub")) as book:
        for name in book.namelist():
            if not name.endswith(".xhtml"):
                continue
            soup = BeautifulSoup(book.read(name),"html.parser")
            for n,tag in enumerate(soup.select("h3"),1):
                h = tag.get_text(strip=True)
                if not h:
                    continue
                for head in heads:
                    if h[0] in forms[head] and (len(h)==1 or h[1] in "（("):
                        evidence[head]["epub"].append(dict(member=name,heading=n,label=h))
    with fitz.open(original("illustrated")) as pdf:
        for _,title,pageno in pdf.get_toc():
            for head in heads:
                if any(re.search(re.escape(c)+r"(?:[（(].{1,3}[）)])?部",title) for c in forms[head]):
                    evidence[head]["illustrated"].append(dict(pdf_page=pageno,section=title.strip().strip("\ue5c5")))
    for key in ["dou","evolution-2","evolution-supplement","illustrated","thousand"]:
        original(key)
        with sqlite3.connect((shelf/(key+".sqlite3")).as_uri()+"?mode=ro",uri=True) as db:
            for head in heads:
                pages = set()
                for char in forms[head]:
                    pages.update(n for n, in db.execute("select distinct page from ocr_line where instr(text,?)>0",(char,)))
                evidence[head]["ocr_pages"][key] = sorted(pages)
    return evidence


def main():
    torch.set_num_threads(1)
    roster = json.loads((OUT/"sources.json").read_text())["files"]
    heads = sorted({f["head"] for f in roster})
    usable, skipped, forms = {},{},{}
    for h in heads:
        forms[h] = {h}
        try:
            r = record(h)
        except ValueError as error:
            skipped[h]=str(error)
            continue
        forms[h].add(r["head"])
        if r["gloss"]:
            usable[h]=r
        else:
            skipped[h]="No eligible English catalogue note"
    books = book_index(heads,forms)
    write(OUT/"books.json",books)
    measurements = []
    for h,r in usable.items():
        q = f"請說明「{h}」的演變，並依次展示甲骨文、金文和小篆。"
        seq = list(usable)
        i = seq.index(h)
        donor = next(usable[k] for k in (seq[i+1:]+seq[:i]) if usable[k]["gloss"]!=r["gloss"])
        stages = r["forms"].copy()
        removed = next(s for s in STAGES if s in stages)
        del stages[removed]
        item = dict(head=h,gloss=r["gloss"],labels=r["labels"],donor=donor["entry"],removed=removed)
        for arm, entry in [("original",r),("exchanged",dict(r,gloss=donor["gloss"])),("removed",dict(r,forms=stages))]:
            result, sheet, output = reply(h,entry,q)
            path = CACHE/"pages"/h/arm
            path.mkdir(parents=True,exist_ok=True)
            (path/"page.png").write_bytes(sheet)
            (path/"answer.png").write_bytes(output)
            item[arm]=result
        measurements.append(item)
    write(OUT/"pages.json",dict(rows=measurements,skipped=skipped))


if __name__=="__main__":
    main()
