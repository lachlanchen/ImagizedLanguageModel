"""Assemble publication/ilm-theory/visual/data.json for the interactive theory page
from frozen evidence only: the Lean citation graph, v3's real backward signals,
E1-E5 summaries and the E4 tangent-kernel diagnostic. Glyph images are the
models' own input pixels (English Print letter cells; Noto Sans CJK SC cells).
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EV = ROOT / "references/evidence"
OUT = ROOT / "publication/ilm-theory/visual/data.json"


def png(img, scale=2):
    a = (255 - (np.asarray(img, np.float32) * (255 if np.asarray(img).max() <= 1 else 1))).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def read(p):
    p = EV / p
    return json.loads(p.read_text()) if p.exists() else None


def units():
    """Information per visual unit, from frozen evidence (bits)."""
    import math
    e11 = read("e11_zh/summary.json")
    words = json.loads((ROOT / "data/ptlm/vocab.json").read_text())
    t = np.load(EV / "ptlm_v3p/teacher_forced.npz")
    y = t["target"].reshape(-1)
    letters = float(np.mean([len(words[i]) for i in y]))
    bits_word = float(-t["lq_B"].reshape(-1).mean() / math.log(2))
    c = np.load(ROOT / "data/zh_glyph/counts.npy").astype(float)
    pz = c[c > 0] / c.sum()
    u = np.load(ROOT / "data/ptlm/memory.npz")["unigram_raw"].astype(float)
    pe = u[u > 0] / u.sum()
    return [
        dict(unit="Chinese character", context=e11["bpc"]["KN+T"]["all"] if e11 else None, unigram=float(-(pz * np.log2(pz)).sum()), capacity=math.log2(22298)),
        dict(unit="English word shape", context=bits_word, unigram=float(-(pe * np.log2(pe)).sum()), capacity=math.log2(len(words))),
        dict(unit="English letter cell", context=bits_word / letters, unigram=None, capacity=math.log2(52)),
    ] + ([dict(unit="Sumerian cuneiform sign", context=cu["kn_test_bits_signs"], unigram=cu["unigram_entropy_signs"], capacity=cu["log2_inventory"])]
         if (cu := read("e13_cuneiform/entropy.json")) else [])


def main():
    from ilm.visual_lm.ptlm_memory import LETTERS
    from scripts.train_ptlm import letter_cells

    cells = letter_cells()
    english = {w: [png(cells[LETTERS.index(c) + 1]) for c in w] for w in ("daelin", "through", "reading")}
    zh = None
    gl = ROOT / "data/zh_glyph/glyphs.npy"
    if gl.exists():
        glyphs = np.load(gl)
        omega = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
        zh = {c: png(glyphs[omega.index(c)] / 255.0) for c in "语言的意义河流湖海喝唱吃叫"}
    v3 = read("dynamics/v3_backward.json")
    eff = read("ptlm_efficiency/summary.json")
    data = dict(
        lean=read("dynamics/lean_graph.json"),
        v3=v3,
        e1e3=dict(
            transformer=[dict(multiple=b["multiple"], exact=b["exact_all"], logloss=b["logloss"]["all"],
                              exact_absent=b["exact_absent"]) for b in eff["E3"]["budgets"]],
            v2=eff["E3"]["target"], verdict=eff["E3"]["verdict"],
            params=eff["E2"]["parameters"], ratio=eff["E2"]["whole_model_parameter_ratio"],
            e2_gap=eff["E2"]["token_minus_glyph"]["logloss"]["all"],
            referent=eff["E1"]["criteria"]["referent_both_correct_B_C_pairs"],
        ),
        e5=read("e5_morphology/summary.json"),
        e4=read("e4_zh/summary.json"),
        e4_data=read("e4_zh/data.json"),
        kernel=read("e4_zh/kernel_transfer.json"),
        e6=read("ptlm_v3p/summary.json"),
        e11=read("e11_zh/summary.json"),
        e18=read("e18_word_discovery/result.json"),
        e12e=read("e12_zh/canonicalise.json"),
        frontier=read("frontier.json"),
        e17=read("e17_cross_era/result.json"),
        e12=read("e12_zh/forms_structure.json"),
        e12_controls=read("e12_zh/controls.json"),
        e14=dict(zh=read("e14/zh.json"), cuneiform=read("e14/cuneiform.json")),
        e12c=read("e12_zh/chunk.json"),
        units=units(),
        e11b=read("e11b_zh/T_long.json"),
        e6_memory=read("ptlm_v3p/memory.json"),
        images=dict(english=english, zh=zh),
    )
    if data["e5"]:
        data["e5"].pop("inflected_examples", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(OUT, OUT.stat().st_size, "bytes;", "e4" if data["e4"] else "no e4", "kernel" if data["kernel"] else "no kernel")


if __name__ == "__main__":
    main()
