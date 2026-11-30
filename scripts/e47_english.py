"""E47 (references/english_reading_protocol.md): the same model on English. Part 1:
the reader's memories on WikiText-2 characters. Part 2: the eye of E40, unchanged,
reading English pages in Latin faces never used, then getting used to each page (E45).

Writes references/evidence/e47_english/result.json; each part and face is saved.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e45_eye_page_rate as e45  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.reader import OTHER, Reader, vocabulary  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

RAW, EVID = ROOT / "data/en/raw", ROOT / "references/evidence/e47_english"
SHA = {"train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7", "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
       "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}
URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/%s-00000-of-00001.parquet"
F = "/usr/share/fonts/"
FACES = {
    "DejaVu Sans": F + "truetype/dejavu/DejaVuSans.ttf", "DejaVu Serif": F + "truetype/dejavu/DejaVuSerif.ttf", "DejaVu Sans Mono": F + "truetype/dejavu/DejaVuSansMono.ttf",
    "FreeSans": F + "truetype/freefont/FreeSans.ttf", "FreeSerif": F + "truetype/freefont/FreeSerif.ttf", "FreeMono": F + "truetype/freefont/FreeMono.ttf",
    "Caladea": F + "truetype/crosextra/Caladea-Regular.ttf", "Caladea Italic": F + "truetype/crosextra/Caladea-Italic.ttf",
    "Carlito": F + "truetype/crosextra/Carlito-Regular.ttf", "Carlito Italic": F + "truetype/crosextra/Carlito-Italic.ttf",
    "GFS Baskerville": F + "truetype/baskerville/GFSBaskerville.otf", "Inter": F + "opentype/inter/Inter-Regular.otf", "Inter Italic": F + "opentype/inter/Inter-Italic.otf",
    "Inter Bold": F + "opentype/inter/Inter-Bold.otf", "JetBrains Mono": F + "truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    "Latin Modern Roman": "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf", "Latin Modern Roman Italic": "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-italic.otf",
}
ITALIC = {"Caladea Italic": "Caladea", "Carlito Italic": "Carlito", "Inter Italic": "Inter", "Latin Modern Roman Italic": "Latin Modern Roman"}
WINDOWS, CTX, ROUNDS, DEV_WINDOWS = 512, e14.CTX, 3, 128


def text_of(split):
    import pandas as pd

    p = RAW / f"{split}.parquet"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == SHA[split], split
    return "".join(pd.read_parquet(p)["text"].tolist())


def cells_in(path, vocab):
    """(cells, has): the 32x32 cell of every character of the vocabulary in this face, drawn as the reader draws its own."""
    from fontTools.ttLib import TTFont

    cmap = TTFont(path, lazy=True).getBestCmap()
    font = ImageFont.truetype(path, 28)
    out, ok = np.zeros((len(vocab), 32, 32), np.uint8), np.zeros(len(vocab), bool)
    for i, c in enumerate(vocab):
        if len(c) != 1 or not c.strip() or c == OTHER or ord(c) not in cmap:
            continue
        im = Image.new("L", (32, 32), 0)
        d = ImageDraw.Draw(im)
        l, t, r, b = d.textbbox((0, 0), c, font=font)
        d.text(((32 - (r - l)) / 2 - l, (32 - (b - t)) / 2 - t), c, font=font, fill=255)
        a = np.asarray(im)
        if a.max() > 0:
            out[i], ok[i] = a, True
    return out, ok


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/en/sources.json").write_text(json.dumps(dict(name="WikiText-2 raw (Salesforce/wikitext, wikitext-2-raw-v1)", licence="CC BY-SA (Wikipedia text)",
                                                               files={k: dict(url=URL % k, sha256=v) for k, v in SHA.items()}), indent=1) + "\n")
    train, dev, test = text_of("train"), text_of("validation"), text_of("test")
    vocab = vocabulary(train)
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda t: np.array([index.get(c, 0) for c in t], np.int64)
    tr, dv, te = enc(train), enc(dev), enc(test)
    n = len(vocab)
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/english_reading_protocol.md", characters=dict(train=len(tr), development=len(dv), test=len(te), distinct=n), faces={})
    c0 = time.process_time()
    plain = Reader.build(tr, vocab, dv, copy=True, log=lambda *_: None)
    if "language" not in res:
        full = Reader.build(tr, vocab, dv, copy=True, page=True, log=lambda *_: None)
        f0 = e14.features(plain.mem, te)
        res["language"] = dict(counts_alone=float(-np.log2((1 - plain.par["eps"]) * f0["kn"] + plain.par["eps"] / n).mean()), count_system=float(e14.apply(f0, plain.par, n).mean()),
                               with_copy_memory=float(plain._bits(f0, *plain._copy_features(te)).mean()))
        if full.topic is not None:
            f1 = full._features(te)
            res["language"].update(with_page_image=float(e14.apply(f1, full.par, n).mean()), with_both=float(full._bits(f1, *full._copy_features(te)).mean()), page_image_lambda=full.topic["lam"])
        res["language"].update(build=plain.info | {k: v for k, v in full.info.items() if "page" in k}, cpu_seconds=round(time.process_time() - c0, 1))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: v for k, v in res["language"].items() if k != "build"}), flush=True)
        del full
    # reading: the eye of E40, the count system (E14 form) as context
    design = json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"]
    eye = Eye(**design)
    canonical = plain.cells()
    known = eye.look(canonical)
    base = CountBase(plain.mem, n, plain.par)
    short, dpage = te[: WINDOWS * CTX + 1], dv[: DEV_WINDOWS * CTX + 1]
    for name, path in FACES.items():
        if name in res["faces"] or not Path(path).exists():
            continue
        t0 = time.time()
        try:
            cells, has = cells_in(path, vocab)
        except Exception as err:  # a face whose file does not load is left out, as registered
            res["faces"][name] = dict(skipped=str(err)[:80])
            continue
        ids = np.flatnonzero(has)
        row_of = -np.ones(n, np.int64)
        row_of[ids] = np.arange(len(ids))
        inst, dinst = row_of[short].copy(), row_of[dpage].copy()
        inst[0] = dinst[0] = -1
        cand, sim = nearest(eye.look(cells[ids]), known, match=eye.match)
        dshown = dinst[1:] >= 0
        best = None
        for b in e19.BETAS:
            h = e33.read_tokens(base, dpage, dinst, cand, sim, b)
            acc = float((h[1:] == dpage[1:])[dshown].mean())
            best = (acc, b) if best is None or acc > best[0] else best
        shape = (best[1] / e33.TAU) * sim.astype(np.float64)
        chain = [e33.read_tokens(base, short, inst, cand, sim, best[1])]
        for _ in range(ROUNDS):
            chain.append(e45.sweep(base, short, inst, cand, shape, chain[-1], n)[1])
        shown = inst[1:] >= 0
        raw = (torch.nn.functional.normalize(torch.from_numpy(cells[ids]).float().flatten(1), dim=-1) @ torch.nn.functional.normalize(torch.from_numpy(canonical).float().flatten(1), dim=-1).T).argmax(1).numpy()
        w = np.bincount(inst[1:][shown], minlength=len(ids)).astype(np.float64)
        res["faces"][name] = dict(characters=int(len(ids)), share_of_inked_characters_in_face=float(shown.sum() / max((np.array([vocab[i].strip() != "" for i in short[1:]])).sum(), 1)), beta=best[1],
                                  raw_pixels=float(w[raw == ids].sum() / w.sum()), eye_alone=float(w[cand[:, 0] == ids].sum() / w.sum()),
                                  first=float((chain[0][1:] == short[1:])[shown].mean()), settled=float((chain[-1][1:] == short[1:])[shown].mean()), seconds=round(time.time() - t0))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["faces"][name].items()}), flush=True)
    Fa = {k: v for k, v in res["faces"].items() if "settled" in v}
    upright = [v["settled"] for k, v in Fa.items() if k not in ITALIC]
    L = res["language"]
    res["summary"] = dict(faces=len(Fa), median_settled_upright=float(np.median(upright)), median_first_upright=float(np.median([v["first"] for k, v in Fa.items() if k not in ITALIC])),
                          median_raw_upright=float(np.median([v["raw_pixels"] for k, v in Fa.items() if k not in ITALIC])),
                          italic_against_upright={k: dict(italic=Fa[k]["settled"], upright=Fa[u]["settled"]) for k, u in ITALIC.items() if k in Fa and u in Fa},
                          copy_memory_gain=L["count_system"] - L["with_copy_memory"], page_image_gain=(L["count_system"] - L["with_page_image"]) if "with_page_image" in L else None)
    res["predictions"] = dict(copy_at_least_0p20_and_page_image_at_least_0p03=bool(res["summary"]["copy_memory_gain"] >= 0.20 and (res["summary"]["page_image_gain"] or 0) >= 0.03),
                              median_upright_at_least_98=bool(res["summary"]["median_settled_upright"] >= 0.98),
                              italics_read_worse=bool(all(v["italic"] < v["upright"] for v in res["summary"]["italic_against_upright"].values())))
    res["decisions"] = dict(memories_carry_over=res["predictions"]["copy_at_least_0p20_and_page_image_at_least_0p03"], eye_carries_over=res["predictions"]["median_upright_at_least_98"])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary=res["summary"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
