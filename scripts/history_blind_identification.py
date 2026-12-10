"""Fit an image-only reader on catalogue training forms and score the pinned encyclopedia roster."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import time

import cairosvg
import cv2
import numpy as np
from PIL import Image
from scipy.linalg import solve

from scripts.history_wikipedia_sources import CACHE, OUT, ROOT, write

DB = ROOT / "data/chinese_origin_library_v1/origin.sqlite3"
MODEL = ROOT / "models/character_history_identity/reader.npz"


def canonical(ink):
    y, x = np.where(ink >= 128)
    if not len(x):
        raise ValueError("The image has no foreground strokes")
    crop = (ink[y.min():y.max()+1, x.min():x.max()+1] >= 128).astype(np.uint8) * 255
    h, w = crop.shape
    size = (max(1, round(28*w/max(h,w))), max(1, round(28*h/max(h,w))))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    out = np.zeros((32, 32), np.uint8)
    x0, y0 = (32-size[0])//2, (32-size[1])//2
    out[y0:y0+size[1], x0:x0+size[0]] = (small >= 128)*255
    if not out.any():
        raise ValueError("No foreground survives reduction to 32 pixels")
    return out


def read_image(data, svg=False):
    if svg:
        data = cairosvg.svg2png(bytestring=data, output_width=256, output_height=256)
    with Image.open(BytesIO(data)) as im:
        rgba = im.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white")
        paper.alpha_composite(rgba)
        return canonical(255-np.asarray(paper.convert("L")))


def feature(tile):
    t = tile.astype(np.float32)/255
    occupancy = cv2.resize(t, (16,16), interpolation=cv2.INTER_AREA).ravel()
    dx = cv2.Sobel(t, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(t, cv2.CV_32F, 0, 1)
    bins = (np.arctan2(dy, dx) % np.pi * (8/np.pi)).astype(int).clip(0,7)
    block = (np.arange(32)[:,None]//8)*4 + np.arange(32)[None,:]//8
    hist = np.bincount((8*block+bins).ravel(), np.hypot(dx,dy).ravel(), minlength=128)
    f = np.r_[occupancy/max(np.linalg.norm(occupancy),1e-10), hist/max(np.linalg.norm(hist),1e-10)]
    return (f/np.linalg.norm(f)).astype(np.float32)


def ranked(scores, classes):
    order = np.argsort(-scores, kind="stable")
    return dict(first_five=classes[order[:5]].tolist(), first_ties=int((scores == scores[order[0]]).sum()))


def run():
    cv2.setNumThreads(1)
    files = json.loads((OUT/"sources.json").read_text())["files"]
    queries = []
    for f in files:
        if f["status"] == "verified":
            data = (CACHE/"commons"/(f["sha1"]+".svg")).read_bytes()
            assert sha256(data).hexdigest() == f["sha256"]
            tile = read_image(data, True)
            queries.append((f, tile))
    excluded = {t.tobytes() for _,t in queries}
    retained = {}
    conflicts = set()
    counts = Counter()
    start = time.monotonic()
    sql = """select e.headword, json_extract(e.fields,'$.traditional'), i.pixels32 from entry e
             join form f using(headword,entry_id) join image i using(svg_sha)
             where e.split='train' and f.has_ink=1 and f.stage in ('oracle','bronze','seal')
             order by e.headword,e.entry_id,f.stage,f.label"""
    with sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True) as db:
        for head, trad, packed in db.execute(sql):
            counts["source_rows"] += 1
            label = trad if trad and len(trad)==1 else head
            if len(label)!=1:
                counts["non_single"] += 1
                continue
            # The catalogue stores paper as one and ink as zero.
            ink = (1-np.unpackbits(np.frombuffer(packed,np.uint8))).reshape(32,32)*255
            try:
                key = canonical(ink).tobytes()
            except ValueError:
                counts["empty"] += 1
                continue
            if key in excluded:
                counts["evaluation_pixel_overlap_rows"] += 1
            elif key in retained and retained[key]!=label:
                conflicts.add(key)
            else:
                retained[key] = label
    for key in conflicts:
        del retained[key]
    X = np.stack([feature(np.frombuffer(b,np.uint8).reshape(32,32)) for b in retained])
    classes, ids, frequency = np.unique(list(retained.values()), return_inverse=True, return_counts=True)
    w = 1/frequency[ids]
    weighted = X.T*w
    gram = weighted @ X + np.eye(X.shape[1])
    rhs = np.zeros((len(classes),X.shape[1]))
    np.add.at(rhs,ids,weighted.T)
    coef = solve(gram,rhs.T,assume_a="pos").astype(np.float32)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(MODEL,classes=classes,coef=coef)
    elapsed = time.monotonic()-start
    predictions = []
    for f,tile in queries:
        x = feature(tile)
        nn = np.full(len(classes),-np.inf)
        np.maximum.at(nn,ids,X @ x)
        predictions.append(dict(name=f["name"],head=f["head"],stage=f["stage"],canonical=sha256(tile.tobytes()).hexdigest(),
                                represented=f["head"] in classes, ridge=ranked(x @ coef,classes),
                                nearest=ranked(nn,classes), prior=ranked(frequency,classes)))
    write(OUT/"identity.json",dict(counts=dict(counts),conflicting_tiles=len(conflicts), retained=len(X),classes=len(classes),
                                   dimensions=X.shape[1],fit_seconds=elapsed,model_sha256=sha256(MODEL.read_bytes()).hexdigest(),
                                   roster_sha256=sha256((OUT/"sources.json").read_bytes()).hexdigest(),predictions=predictions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,help="Score a supplied black-on-white raster or SVG with the published ridge reader")
    a = p.parse_args()
    if a.image:
        with np.load(MODEL) as model:
            x = feature(read_image(a.image.read_bytes(),a.image.suffix.lower()==".svg"))
            print(json.dumps(ranked(x@model["coef"],model["classes"]),ensure_ascii=False))
    else:
        run()
