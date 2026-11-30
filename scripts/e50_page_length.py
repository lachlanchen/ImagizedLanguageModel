"""E50 (references/page_length_protocol.md): how much page does the reader need, and
does the slant belong in the page rule? A second set of faces never seen, eight
passages never read, pages of 64 to 2,048 characters. Arm C: the page decides. Arm D:
the same with the page's slant taken out inside the eye's frame. The shape weight is
fixed; nothing about a face is fitted to labels.

Writes references/evidence/e50_page_length/result.json; saved face by face.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e33_one_layer as e33  # noqa: E402
import e47_english as e47  # noqa: E402
from ilm import settle  # noqa: E402
from ilm.eye import Eye, nearest, slant, slant_moments  # noqa: E402
from ilm.reader import Reader  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402

EVID, FONTS = ROOT / "references/evidence/e50_page_length", ROOT / "data/fonts/latin2"
CTX, ROUNDS, BETA = e14.CTX, 3, 4.0
STARTS, WINDOWS = [4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000], [1, 2, 4, 8, 16, 32]
PAIRS = {"Alegreya": "Alegreya%s[wght].ttf", "EB Garamond": "EBGaramond%s[wght].ttf", "Lora": "Lora%s[wght].ttf", "Nunito": "Nunito%s[wght].ttf", "Work Sans": "WorkSans%s[wght].ttf",
         "Source Sans 3": "SourceSans3%s[wght].ttf", "Source Code Pro": "SourceCodePro%s[wght].ttf", "Karla": "Karla%s[wght].ttf", "Bitter": "Bitter%s[wght].ttf",
         "Libre Franklin": "LibreFranklin%s[wght].ttf", "Vollkorn": "Vollkorn%s[wght].ttf", "Rubik": "Rubik%s[wght].ttf"}
TEXT = {**{k: v % "" for k, v in PAIRS.items()}, **{k + " Italic": v % "-Italic" for k, v in PAIRS.items()},
        "Cardo": "Cardo-Regular.ttf", "Cardo Italic": "Cardo-Italic.ttf", "Neuton": "Neuton-Regular.ttf", "Neuton Italic": "Neuton-Italic.ttf"}
SCRIPT = {"Pacifico": "Pacifico-Regular.ttf", "Great Vibes": "GreatVibes-Regular.ttf", "Satisfy": "Satisfy-Regular.ttf", "Sacramento": "Sacramento-Regular.ttf", "Shadows Into Light": "ShadowsIntoLight.ttf",
          "Permanent Marker": "PermanentMarker-Regular.ttf", "Gloria Hallelujah": "GloriaHallelujah.ttf", "Homemade Apple": "HomemadeApple-Regular.ttf", "Cutive Mono": "CutiveMono-Regular.ttf",
          "UnifrakturCook": "UnifrakturCook-Bold.ttf", "Pirata One": "PirataOne-Regular.ttf", "Lobster": "Lobster-Regular.ttf", "Righteous": "Righteous-Regular.ttf", "VT323": "VT323-Regular.ttf"}


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/page_length_protocol.md", starts=STARTS, characters=[w * CTX for w in WINDOWS], shape_weight=BETA, faces={})
    reader = Reader.load(ROOT / "models/reader_en")  # the committed English reader: its counts are those of E47
    vocab, n = reader.vocab, len(reader.vocab)
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda t: np.array([index.get(c, 0) for c in t], np.int64)
    tr, te = enc(e47.text_of("train")), enc(e47.text_of("test"))
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    canonical = reader.cells()
    known = eye.look(canonical)
    printed = canonical.reshape(n, -1).max(1) > 0
    reference = slant(slant_moments(canonical), np.bincount(tr, minlength=n) * printed)
    base, eps = CountBase(reader.mem, n, reader.par), reader.par["eps"]
    right = lambda hist, t, C: settle.right_log_probs(reader.mem, eps, n, hist, t, C)
    for name, file in {**TEXT, **SCRIPT}.items():
        path = FONTS / file
        if name in res["faces"] or not path.exists():
            continue
        t0 = time.time()
        cells, has = e47.cells_in(str(path), vocab)
        ids = np.flatnonzero(has)
        _, keep, form = np.unique(cells[ids].reshape(len(ids), -1), axis=0, return_index=True, return_inverse=True)
        pictures = cells[ids][keep]  # a form is a distinct picture
        form_of = -np.ones(n, np.int64)
        form_of[ids] = form.reshape(-1)
        mom = slant_moments(pictures)
        pages = {}
        for start in STARTS:
            for w in WINDOWS:
                short = te[start * CTX : (start + w) * CTX + 1]
                inst = form_of[short].copy()
                inst[0] = -1
                shown = inst[1:] >= 0
                on = np.unique(inst[inst >= 0])
                sub = -np.ones(len(pictures), np.int64)
                sub[on] = np.arange(len(on))
                pinst = np.where(inst >= 0, sub[np.maximum(inst, 0)], -1)
                Wi = e14.windows(pinst)

                def left(hist):
                    Wh = e14.windows(hist)
                    for j in range(1, CTX + 1):
                        m = np.flatnonzero(Wi[:, j] >= 0)
                        if len(m):
                            yield m * CTX + j, e19.dense_at(base, Wh[m], j)

                acc = lambda h: float((h[1:] == short[1:])[shown].mean())
                page = dict(inked=int(shown.sum()), forms=int(len(on)))
                for arm, t in (("C", 0.0), ("D", slant(mom, np.bincount(inst[1:][shown], minlength=len(pictures)).astype(np.float64)) - reference)):
                    q = eye.look(pictures, t)
                    cand, sim = nearest(q, known, match=eye.match)
                    first = e33.read_tokens(base, short, inst, cand, sim, BETA)
                    full = ((BETA / e33.TAU) * eye.match(q[on], known).numpy()).astype(np.float32)
                    full[:, ~printed] = -1e4  # a sign with no printed form cannot be the reading of an inked cell
                    h, done = settle.settle(first, pinst, left, n, full, right, settle.joint_score(reader.mem, eps, n, pinst, full), rounds=ROUNDS)
                    page[arm] = dict(first=acc(first), after=acc(h), rounds=done, slant=float(t))
                pages[f"{start}:{w * CTX}"] = page
        res["faces"][name] = dict(kind="script or display" if name in SCRIPT else ("italic" if name.endswith("Italic") else "upright"), file=file, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  forms=int(len(pictures)), pages=pages, seconds=round(time.time() - t0))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, {c: round(float(np.median([p["D"]["after"] for k, p in pages.items() if k.endswith(f":{c}")])), 4) for c in res["characters"]}, res["faces"][name]["seconds"], flush=True)
    F = res["faces"]
    if len(F) < sum((FONTS / f).exists() for f in {**TEXT, **SCRIPT}.values()):
        return

    def table(kinds, arm, key="after"):
        rows = {}
        for c in res["characters"]:
            v = np.array([p[arm][key] for f in F.values() if f["kind"] in kinds for k, p in f["pages"].items() if k.endswith(f":{c}")])
            rows[str(c)] = dict(pages=int(len(v)), median=float(np.median(v)), mean=float(v.mean()), share_at_98_or_more=float((v >= 0.98).mean()))
        return rows

    text, every = ("upright", "italic"), ("upright", "italic", "script or display")
    S = dict(text={a: table(text, a) for a in "CD"}, upright={a: table(("upright",), a) for a in "CD"}, italic={a: table(("italic",), a) for a in "CD"}, script_or_display={a: table(("script or display",), a) for a in "CD"},
             everything={a: table(every, a) for a in "CD"}, first_reading=dict(text=table(text, "D", "first"), script_or_display=table(("script or display",), "D", "first")))
    allp = [p["D"] for f in F.values() for p in f["pages"].values()]
    S["pages"] = len(allp)
    S["share_falling_a_point_below_first"] = float(np.mean([p["after"] < p["first"] - 0.01 for p in allp]))
    res["summary"] = S
    P = dict(four_lines=bool(S["text"]["D"]["256"]["median"] >= 0.99 and S["text"]["D"]["256"]["share_at_98_or_more"] >= 0.90),
             one_line=bool(S["text"]["D"]["64"]["median"] >= 0.98 and S["text"]["D"]["64"]["share_at_98_or_more"] >= 0.55),
             script_and_display=bool(S["script_or_display"]["D"]["1024"]["median"] >= 0.98 and S["script_or_display"]["D"]["1024"]["share_at_98_or_more"] >= 0.65),
             slant=bool(S["italic"]["D"]["256"]["mean"] - S["italic"]["C"]["256"]["mean"] >= 0.05 and abs(S["upright"]["D"]["256"]["mean"] - S["upright"]["C"]["256"]["mean"]) < 0.003),
             no_fall=bool(S["share_falling_a_point_below_first"] < 0.02))
    res["predictions"] = P
    res["decisions"] = dict(four_lines_are_enough=P["four_lines"], the_slant_belongs_in_the_page_rule=P["slant"])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(text_D=S["text"]["D"], script_D=S["script_or_display"]["D"], italic_C_256=S["italic"]["C"]["256"], fall=S["share_falling_a_point_below_first"], predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
