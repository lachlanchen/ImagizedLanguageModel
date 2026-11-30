"""E54 (references/line_cuts_protocol.md): more places to cut. The line reader of E53
with two settings changed (more candidate cuts, word gaps from a mixture), on 46 faces
never seen and two passages never read; the reader of E53 on the first passage as control.

  python3 scripts/e54_line_cuts.py 0     faces with even index
  python3 scripts/e54_line_cuts.py 1     faces with odd index
  python3 scripts/e54_line_cuts.py       both halves present: the result

Writes references/evidence/e54_line_cuts/result.json; each half is saved face by face.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e53_line_reading as e53  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

EVID, FONTS = ROOT / "references/evidence/e54_line_cuts", ROOT / "data/fonts/latin4"
STARTS, LINES, WIDTH = [7000, 11000], 24, 64
CHANGED = dict(sense_for_gaps="mixture", always=True, depth=0.8, max_atoms=6)
PAIRS = {"Merriweather": "Merriweather%s[opsz,wdth,wght].ttf", "Cormorant": "Cormorant%s[wght].ttf", "Mulish": "Mulish%s[wght].ttf", "Exo 2": "Exo2%s[wght].ttf", "Cabin": "Cabin%s[wdth,wght].ttf",
         "Asap": "Asap%s[wdth,wght].ttf", "Archivo": "Archivo%s[wdth,wght].ttf", "IBM Plex Sans": "IBMPlexSans%s[wdth,wght].ttf", "Public Sans": "PublicSans%s[wght].ttf", "Chivo": "Chivo%s[wght].ttf",
         "Figtree": "Figtree%s[wght].ttf", "Roboto Mono": "RobotoMono%s[wght].ttf"}
STATIC = {"Gentium Plus": "GentiumPlus", "Charis SIL": "CharisSIL", "Barlow": "Barlow", "Kanit": "Kanit", "Sarabun": "Sarabun", "Alegreya Sans": "AlegreyaSans", "Ubuntu Mono": "UbuntuMono"}
FACES = {**{k: v % "" for k, v in PAIRS.items()}, **{k + " Italic": v % "-Italic" for k, v in PAIRS.items()},
         **{f"{k}{'' if s == 'Regular' else ' Italic'}": f"{f}-{s}.ttf" for k, f in STATIC.items() for s in ("Regular", "Italic")},
         "Manrope": "Manrope[wght].ttf", "Heebo": "Heebo[wght].ttf", "Quicksand": "Quicksand[wght].ttf", "Lexend": "Lexend[wght].ttf", "Outfit": "Outfit[wght].ttf", "Sora": "Sora[wght].ttf",
         "Inconsolata": "Inconsolata[wdth,wght].ttf", "Share Tech Mono": "ShareTechMono-Regular.ttf"}


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    half = int(sys.argv[1]) if len(sys.argv) > 1 else None
    names = [n for n in FACES if (FONTS / FACES[n]).exists()]
    if half is not None:
        partial = EVID / f"partial_{half}.json"
        res = json.loads(partial.read_text()) if partial.exists() else {}
        reader = Reader.load(ROOT / "models/reader_en")
        vocab, n = reader.vocab, len(reader.vocab)
        space, eps = reader.index[" "], reader.par["eps"]
        test, train = e47.text_of("test"), e47.text_of("train")
        eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
        own = ImageFont.truetype(FONT, 28, index=FONT_INDEX)
        protos = lines.prototype_cells(vocab, own)
        known = eye.look(protos)
        printed = protos.reshape(n, -1).max(1) > 0
        uni = np.maximum(reader.mem.unigram[2 : 2 + n].astype(np.float64), 0) * printed
        ink_mean = float((protos.reshape(n, -1).sum(1) / 255.0 * uni).sum() / uni.sum())
        sample = train[: WIDTH * 60].replace("\n", " ")
        reference = lines.line_slant([lines.render_line(" ".join(sample[i : i + WIDTH].split()), own) for i in range(0, len(sample), WIDTH)])
        for name in names[half::2]:
            if name in res:
                continue
            t0 = time.time()
            font = ImageFont.truetype(str(FONTS / FACES[name]), 28)
            pages = {}
            for k, start in enumerate(STARTS):
                text = test[start * 64 : start * 64 + LINES * WIDTH].replace("\n", " ")
                truth = [t for t in (" ".join(text[i : i + WIDTH].split()) for i in range(0, len(text), WIDTH)) if t]
                images = [lines.render_line(t, font) for t in truth]
                total = sum(len(t) for t in truth)
                score = lambda R: 1 - sum(e53.distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, R)) / total
                first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, **CHANGED)
                page = dict(characters=total, first=score(first), after=score(after), example=dict(text=truth[0], after="".join(vocab[x] for x in after[0])))
                if k == 0:  # the reader of E53 on the same page
                    _, control = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference)
                    page["e53_reader"] = score(control)
                pages[str(start)] = page
            res[name] = dict(kind="italic" if name.endswith("Italic") else "upright", file=FACES[name], sha256=hashlib.sha256((FONTS / FACES[name]).read_bytes()).hexdigest(), pages=pages, seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
            print(name, [(round(p["first"], 4), round(p["after"], 4)) for p in pages.values()], "E53 reader", round(pages[str(STARTS[0])]["e53_reader"], 4), res[name]["seconds"], flush=True)
        return
    F = {}
    for h in (0, 1):
        p = EVID / f"partial_{h}.json"
        if p.exists():
            F.update(json.loads(p.read_text()))
    if len(F) < len(names):
        raise SystemExit(f"{len(F)} of {len(names)} faces done")
    F = {n: F[n] for n in names}
    S = {}
    for kind in ("upright", "italic"):
        rows = [f for f in F.values() if f["kind"] == kind]
        v = np.array([p["after"] for f in rows for p in f["pages"].values()])
        a = np.array([[f["pages"][str(STARTS[0])]["e53_reader"], f["pages"][str(STARTS[0])]["after"]] for f in rows])
        S[kind] = dict(faces=len(rows), pages=int(len(v)), first_median=float(np.median([p["first"] for f in rows for p in f["pages"].values()])), median=float(np.median(v)), mean=float(v.mean()), lowest_page=float(v.min()),
                       share_at_95_or_more=float((v >= 0.95).mean()), share_at_98_or_more=float((v >= 0.98).mean()), same_pages=dict(e53_reader_mean=float(a[:, 0].mean()), changed_mean=float(a[:, 1].mean()),
                       e53_reader_median=float(np.median(a[:, 0])), changed_median=float(np.median(a[:, 1])), pages_better=int((a[:, 1] > a[:, 0]).sum()), pages_worse=int((a[:, 1] < a[:, 0]).sum())))
    P = dict(upright=bool(S["upright"]["median"] >= 0.98 and S["upright"]["share_at_95_or_more"] >= 0.80), italic=bool(S["italic"]["median"] >= 0.95),
             against_e53=bool(S["upright"]["same_pages"]["changed_mean"] - S["upright"]["same_pages"]["e53_reader_mean"] >= 0.02 and S["italic"]["same_pages"]["changed_mean"] >= S["italic"]["same_pages"]["e53_reader_mean"]))
    res = dict(protocol="references/line_cuts_protocol.md", starts=STARTS, lines=LINES, width=WIDTH, changed=CHANGED, faces=F, summary=S, predictions=P, decisions=dict(reads_lines_not_cut_into_cells=P["upright"]))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(summary=S, predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
