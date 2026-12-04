"""Address complete OBIMD sign groups and paired original-polarity image strips."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/oracle_account_data"
PRIVATE = ROOT / "artifacts/oracle_account_data"
CORPUS = ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz"
ATLAS = ROOT / "datasets/ilm_etym/glyphs/obimd_oracle.parquet"
ORIGINAL = ROOT / "artifacts/oracle_semantic_sources/data.json"
RUBBINGS = ROOT / "artifacts/oracle_rubbing_source/rubbing.zip"
VIEWS = ("facsimile", "rubbing")
KINDS = re.compile(r"InscriptionSentence\d*")
EMPTY = bytes([255])*4096


def hash_file(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_of(piece):
    if piece.startswith("HD"):
        return "huadong"
    if not re.fullmatch(r"H\d+",piece):
        raise ValueError(f"Unrecognized catalogue {piece}")
    residue = int(sha256(("oracle-account-reader-v1|"+piece).encode()).hexdigest()[:8],16)%10
    return "heji" if residue == 0 else "fit"


def jsonlines(path):
    with gzip.open(path,"rt") as stream:
        yield from map(json.loads,stream)


def write_rows(path, rows):
    raw = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    path.write_bytes(gzip.compress(raw,mtime=0))


def rubbing_cell(image, box):
    try:
        x,y,w,h = [int(float(v)) for v in box.split(",")]
    except (ValueError, AttributeError):
        return None
    if min(w,h) <= 1 or min(x,y)<0 or x+w > image.width or y+h > image.height:
        return None
    crop = image.crop((x,y,x+w,y+h))
    if crop.getextrema()[0] == crop.getextrema()[1]:
        return None
    pixels = np.asarray(crop)
    border = np.concatenate((pixels[0],pixels[-1],pixels[:,0],pixels[:,-1]))
    size = (max(1,round(64*w/max(w,h))),max(1,round(64*h/max(w,h))))
    square = Image.new("L",(64,64),int(np.median(border)))
    square.paste(crop.resize(size,Image.Resampling.BILINEAR),((64-size[0])//2,(64-size[1])//2))
    return np.asarray(square) if square.getextrema()[0]!=square.getextrema()[1] else None


def png(cells):
    grid = np.ascontiguousarray(np.concatenate(list(cells),axis=1))
    out = BytesIO()
    Image.fromarray(grid).save(out, format="PNG", compress_level=1)
    return out.getvalue()


@lru_cache(maxsize=2)
def bank(view):
    if view not in VIEWS:
        raise ValueError(view)
    return np.load(PRIVATE/(view+".npy"),mmap_mode="r",allow_pickle=False)


def strip(row,view):
    return png(bank(view)[row["start"]:row["start"]+len(row["cells"])])


def roster(split):
    name = "fit.jsonl.gz" if split=="fit" else split+".sources.jsonl.gz"
    if split not in ("fit","heji","huadong"):
        raise ValueError(split)
    p=PUBLIC/name
    if hash_file(p)!=json.loads((PUBLIC/"preparation.json").read_bytes())["files"][name]:
        raise ValueError("Changed split roster")
    return jsonlines(p)


def prepare():
    if (PUBLIC/"preparation.json").exists():
        raise FileExistsError(PUBLIC/"preparation.json")
    if hash_file(RUBBINGS)!="4d07dca94e94c2d17edd7fa25be72b5673161c0c2d03dac4d2c094e5341b7747":
        raise ValueError("Unexpected rubbing archive")
    if hash_file(ORIGINAL)!="b504b0d4e7a0126d494c161f5445c5ee4225659ff5e94182685fce35d261aa19":
        raise ValueError("Unexpected publisher edition")
    PUBLIC.mkdir(exist_ok=True,parents=True); PRIVATE.mkdir(exist_ok=True,parents=True)
    pieces = list(jsonlines(CORPUS))
    native = json.loads(ORIGINAL.read_bytes())
    if len(native)!=len(pieces):
        raise ValueError("Piece count mismatch")
    size=sum(len(g["signs"]) for p in pieces for g in p["groups"] if KINDS.fullmatch(g["kind"]))
    banks={v:np.lib.format.open_memmap(PRIVATE/(v+".npy"),mode="w+",dtype=np.uint8,shape=(size,64,64)) for v in VIEWS}
    glyphs=defaultdict(deque)
    for batch in pq.ParquetFile(ATLAS).iter_batches(columns=["glyph_id","bits","label"]):
        for r in batch.to_pylist():
            glyphs[r["glyph_id"]].append((r["bits"],r["label"]))
    rows=[]; labels={}; offset=0; excluded=Counter()
    with ZipFile(RUBBINGS) as archive:
        for source, original in zip(pieces,native,strict=True):
            piece=source["piece"]
            if piece!=original["RubbingName"]: raise ValueError("Piece address mismatch")
            if not any(KINDS.fullmatch(g["kind"]) for g in source["groups"]): continue
            with Image.open(BytesIO(archive.read(original["Rubbing"]))) as im: rubbing=im.convert("L")
            for gi,(g,group) in enumerate(zip(source["groups"],original["RecordUtilSentenceGroupVoList"] or [],strict=True)):
                if not KINDS.fullmatch(g["kind"]) or not g["signs"]: continue
                children=sorted(group["RecordUtilOracleCharVoList"] or [],key=lambda c:c.get("OrderNumber",0))
                if g["kind"]!=group["GroupCategory"]: raise ValueError("Group mismatch")
                cells=[]; gold=[]; start=offset
                for s,c in zip(g["signs"],children,strict=True):
                    if (c.get("Label") or None)!=(s["label"] or None): raise ValueError("Label address mismatch")
                    views={"facsimile":None,"rubbing":rubbing_cell(rubbing,c.get("Position"))}
                    if s.get("glyph_id"):
                        bits,raw= glyphs[s["glyph_id"]].popleft()
                        if (raw or None)!=(s["label"] or None): raise ValueError("Facsimile address mismatch")
                        views["facsimile"]=255*(1-np.unpackbits(np.frombuffer(bits,dtype=np.uint8)).reshape(64,64))
                    cell={"order":c.get("OrderNumber",0)}
                    for view,m in views.items():
                        if m is not None and np.ptp(m)>0:
                            cell[view]=sha256(m.tobytes()).hexdigest();banks[view][offset]=m
                        else:
                            cell[view]=None;banks[view][offset].fill(255)
                    cells.append(cell);gold.append([s["label"] or None,s["char"] or None]);offset+=1
                if not any(c[v] for c in cells for v in VIEWS):
                    excluded["no_picture"]+=1;continue
                key=f"{piece}/{gi}"
                sources={v:sha256(png(banks[v][start:offset])).hexdigest() for v in VIEWS}
                rows.append(dict(id=key,piece=piece,group=gi,start=start,cells=cells,sources=sources,split=split_of(piece)))
                labels[key]=gold
    if size!=offset: raise ValueError("Position count mismatch")
    for b in banks.values():b.flush()
    held={v:{r["sources"][v] for r in rows if r["split"]!="fit" and any(c[v] for c in r["cells"])} for v in VIEWS}
    admitted=defaultdict(list)
    for r in rows:
        if r["split"]=="fit":
            if any(r["sources"][v] in held[v] and any(c[v] for c in r["cells"]) for v in VIEWS):
                excluded["fit_equal_held_strip"]+=1;continue
            r["labels"]=labels[r["id"]]
        admitted[r["split"]].append(r)
    counts={};files={}
    for split,rr in sorted(admitted.items()):
        name="fit.jsonl.gz" if split=="fit" else split+".sources.jsonl.gz"
        write_rows(PUBLIC/name,rr);files[name]=hash_file(PUBLIC/name)
        counts[split]=dict(groups=len(rr),pieces=len({r["piece"] for r in rr}),cells=sum(len(r["cells"]) for r in rr),
                           visible={v:sum(bool(c[v]) for r in rr for c in r["cells"]) for v in VIEWS})
    pins=[CORPUS,ATLAS,ORIGINAL,RUBBINGS,ROOT/"references/oracle_account_reader_protocol.md",Path(__file__).resolve()]
    result=dict(files=files,counts=counts,excluded=dict(excluded),physical={v:hash_file(PRIVATE/(v+".npy")) for v in VIEWS},
                bindings={str(p.relative_to(ROOT)):hash_file(p) for p in pins})
    (PUBLIC/"preparation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(counts))


if __name__=="__main__":
    prepare()
