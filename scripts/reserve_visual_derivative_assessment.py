"""Reserve one source per component on both complete source-only folds."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path

DATA = Path("references/evidence/affix_definition_data")
OUT = Path("references/evidence/visual_derivative_assessment")
PROTOCOL = Path("references/visual_derivative_assessment_protocol.md")
SPLITS = ("dev", "test")
FIELDS = ("head","base","affix","base_gloss")
N_PANEL = 24


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        state = hashlib.sha256()
        for chunk in iter(lambda:stream.read(1<<20), b""):
            state.update(chunk)
    return state.hexdigest()


def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()


def png_bytes(img):
    if isinstance(img, bytes):
        return img
    buf=io.BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


def source_bytes(row):
    from ilm import derivative_ink
    return png_bytes(derivative_ink.source(*(row[k] for k in FIELDS),face="primary"))


def read_rows(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def write_checked(path,raw):
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError(f"An existing assessment file differs: {path}")
    path.write_bytes(raw)


def reserve(preparation_pin):
    from ilm import derivative_ink
    prep = DATA/"preparation.json"
    assert file_sha(prep)==preparation_pin
    actual = json.loads(prep.read_bytes())
    fit = read_rows(DATA/"fit.jsonl.gz")
    occupied = {r["group"] for r in fit}
    ids = {r["id"] for r in fit}
    inputs = {tuple(r[k] for k in FIELDS) for r in fit}
    panels,counts,bindings={}, {}, {}
    OUT.mkdir(parents=True,exist_ok=True)
    for split in SPLITS:
        fname=split+".sources.jsonl.gz"
        src_path=DATA/fname
        assert actual["files"][fname]==file_sha(src_path)
        rows=read_rows(src_path)
        assert not any("definitions" in r for r in rows)
        assert len({r["id"] for r in rows})==len(rows)
        assert not (set(r["id"] for r in rows) & ids)
        assert not (set(r["group"] for r in rows) & occupied)
        ids.update(r["id"] for r in rows)
        occupied.update(r["group"] for r in rows)
        groups=defaultdict(list)
        native=[]
        tuples=Counter(tuple(r[k] for k in FIELDS) for r in rows)
        for i,r in enumerate(rows):
            groups[r["group"]].append(i)
            original=source_bytes(r)
            decoded=derivative_ink.read_source(original)
            assert all(decoded[k]==r[k] for k in FIELDS),r["id"]
            assert sha(original) == r["source"], r["id"]
            native.append(r["source"])
        assert len(groups)>=N_PANEL, f"{split} has only {len(groups)} eligible components"
        ordering=sorted(groups,key=lambda g:(sha(compact(["visual-derivative-component-v1",split,g])),g.encode()))
        panel=[]
        for g in ordering[:N_PANEL]:
            i=min(groups[g],key=lambda n:(sha(compact(["visual-derivative-source-v1",split,g,rows[n]["id"]])),rows[n]["id"].encode()))
            panel.append(dict(id=rows[i]["id"],group=g,ordinal=i,source=native[i],split=split))
        panels[split]=panel
        addresses=[]
        for i,r in enumerate(rows):
            j=(i+1)%len(rows)
            while rows[j]["group"]==r["group"]:
                j=(j+1)%len(rows)
            addresses.append(dict(id=r["id"],group=r["group"],ordinal=i,source=native[i],donor_id=rows[j]["id"]))
        output=OUT/fname
        write_checked(output,gzip.compress(b"".join(compact(r)+b"\n" for r in addresses),mtime=0))
        bindings[str(output)]=file_sha(output)
        counts[split]=dict(cases=len(rows),groups=len(groups),panel=len(panel),
            repeated_physical_sources=len(native)-len(set(native)),input_overlap_with_preceding_splits=len(set(tuples)&inputs))
        inputs.update(tuples)
    for p in [DATA/"fit.jsonl.gz",*(DATA/(s+".sources.jsonl.gz") for s in SPLITS)]:
        assert actual["files"][p.name]==file_sha(p)
        bindings[str(p)]=file_sha(p)
    result=dict(preparation_sha256=preparation_pin,cases=panels,counts=counts,bindings=bindings,
        protocol_sha256=file_sha(PROTOCOL),source_codec_sha256=file_sha(Path(derivative_ink.__file__)),
        verifier_sha256=file_sha(Path(__file__)),fit_cases=len(fit))
    write_checked(OUT/"reservation.json",json.dumps(result,ensure_ascii=False,indent=2).encode()+b"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("preparation_sha256")
    reserve(ap.parse_args().preparation_sha256)
