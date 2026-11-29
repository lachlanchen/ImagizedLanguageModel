"""Evaluate PTLM v1 on the frozen held books exactly as registered.

Writes per-target arrays and generated runs to data/ptlm/eval/, original
output pixels to references/evidence/ptlm_v1/outputs.zip, and every endpoint
with book-bootstrap intervals to references/evidence/ptlm_v1/results.json.
"""

import io
import json
import math
import pickle
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ilm.visual_lm.ptlm import FIRST_TARGET, N_TARGET, P_PAGE, PTLM, PTLM2, PTLM2Token, PTLM3, S_SEG, build_batch, to_torch  # noqa: E402

from ilm.visual_lm.ptlm_v4 import PTLM4  # noqa: E402  (E7)
CLASSES = {"v1": PTLM, "v2": PTLM2, "v3": PTLM3, "v2tok": PTLM2Token, "v3p": PTLM3, "v4": PTLM4, "v3m": PTLM3, "v3x": PTLM3}
MEMORY_FILE = {"v3p": "memory_pruned.npz", "v3m": "memory_mkn.npz", "v3x": "memory_x.npz"}  # E6, E9, E10
SIDE_SUFFIX = {"v3x": "_x"}  # E10: extended vocabulary side arrays
from ilm.visual_lm.ptlm_memory import LETTERS, PAD, RunMemory, scan_text  # noqa: E402
from scripts.train_ptlm import letter_cells  # noqa: E402

WORK = ROOT / "data/ptlm"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
EVID = ROOT / f"references/evidence/ptlm_{VERSION}"
MODELS = ROOT / "models"
BATCH = 48
GEN_START = 16
BOOT = 2000
MARK_CHAR = {1: ".", 2: "'", 3: ";", 4: ",", 5: ":", 6: "-", 7: "*"}


class Side:
    """Vocabulary-indexed side arrays, extensible for new runs at evaluation."""

    def __init__(self):
        sfx = SIDE_SUFFIX.get(VERSION, "")
        self.words = json.loads((WORK / f"vocab{sfx}.json").read_text())
        self.index = {w: i for i, w in enumerate(self.words)}
        self.log_spell = np.load(WORK / f"log_spell{sfx}.npy")
        self.idf = np.load(WORK / f"idf{sfx}.npy")
        self.letters = np.load(WORK / f"letters{sfx}.npy")
        self.lengths = np.load(WORK / f"lengths{sfx}.npy")
        with open(WORK / "spelling.pkl", "rb") as f:
            self.spell = pickle.load(f)
        self.idf_new = float(self.idf.max())

    def ids(self, runs):
        out = []
        new = []
        for w in runs:
            i = self.index.get(w)
            if i is None:
                i = len(self.words)
                self.index[w] = i
                self.words.append(w)
                new.append(w)
            out.append(i)
        if new:
            pos = {c: k + 1 for k, c in enumerate(LETTERS)}
            lt = np.zeros((len(new), self.letters.shape[1]), self.letters.dtype)
            ln = np.zeros(len(new), self.lengths.dtype)
            for k, w in enumerate(new):
                codes = [pos[c] for c in w[: lt.shape[1]]]
                lt[k, : len(codes)] = codes
                ln[k] = len(codes)
            self.letters = np.concatenate([self.letters, lt])
            self.lengths = np.concatenate([self.lengths, ln])
            self.log_spell = np.concatenate([self.log_spell, [self.spell.logprob(w) for w in new]])
            self.idf = np.concatenate([self.idf, np.full(len(new), self.idf_new)])
        return np.array(out, np.int64)


def load_model(arm, side, version=VERSION):
    model = CLASSES[version](letter_cells(), side.letters, side.lengths)
    state = load_file(str(MODELS / f"ptlm_{version}" / arm / "weights.safetensors"))
    for k in ("letters", "lengths"):
        state.pop(k, None)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def sync_buffers(model, side):
    if isinstance(model, PTLM2Token):
        return  # the token twin maps new runs to its unknown row
    model.letters = torch.as_tensor(side.letters, dtype=torch.int64)
    model.lengths = torch.as_tensor(side.lengths, dtype=torch.int64)


def batch_for(ex, idx, memory, side, page_source=None, generated=None, page_generated=None):
    return build_batch(ex, idx, memory, side.log_spell, side.idf, side.lengths.astype(np.float64),
                       page_source=page_source, generated=generated, page_generated=page_generated)


@torch.no_grad()
def predict(model, tb, tilt=True):
    out = model(tb, tilt=tilt)
    best = out["log_q_cand"].argmax(2)
    pred = tb["U"].gather(1, best)
    return out, pred


# ------------------------------------------------------------------ statistics


def boot_mean(values, books, mask=None, reps=BOOT, seed=7):
    """Book-bootstrap mean of `values` over `mask` (paired differences: pass the difference)."""
    mask = np.ones(len(values), bool) if mask is None else mask
    v, bk = values[mask].astype(np.float64), books[mask]
    ub, inv = np.unique(bk, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ub), size=(reps, len(ub)))
    stats = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return dict(mean=float(v.mean()) if len(v) else math.nan, lo=float(lo), hi=float(hi), n=int(mask.sum()))


# ------------------------------------------------------------------ teacher forcing


def teacher_forced(models, ex, memory, side):
    n = len(ex["seg"])
    rec = {k: [] for k in ("lq_A", "lq_B", "lq_C", "pred_A", "pred_B", "pred_C", "inC_B", "inC_C",
                           "present", "in_page", "target", "rule", "sep_B", "sep_C",
                           "cond_A", "cond_B", "cond_C", "npred_A", "npred_B", "npred_C")}
    for s in range(0, n, BATCH):
        idx = np.arange(s, min(n, s + BATCH))
        b = batch_for(ex, idx, memory, side)
        tb = to_torch(b)
        oA, pA = predict(models["base"], tb, tilt=False)
        oB, pB = predict(models["aware"], tb)
        bc = batch_for(ex, idx, memory, side, page_source=ex["donor"])
        tc = to_torch(bc)
        oC, pC = predict(models["blind"], tc)
        rec["lq_A"].append(oA["log_q_target"].numpy())
        rec["lq_B"].append(oB["log_q_target"].numpy())
        rec["lq_C"].append(oC["log_q_target"].numpy())
        rec["pred_A"].append(pA.numpy())
        rec["pred_B"].append(pB.numpy())
        rec["pred_C"].append(pC.numpy())
        rec["inC_B"].append(oB["in_c"].numpy())
        rec["inC_C"].append(oC["in_c"].numpy())
        rec["present"].append(b["present"])
        rec["in_page"].append(b["in_page"])
        rec["target"].append(b["target"])
        rec["rule"].append(memory.count_rule(b["ctx"].reshape(-1, 3)).reshape(len(idx), N_TARGET))
        rec["sep_B"].append(oB["sep_logits"].argmax(-1).numpy())
        rec["sep_C"].append(oC["sep_logits"].argmax(-1).numpy())
        hist = tb["true_hist"] & tb["valid"]
        for arm, o, t_ in (("A", oA, tb), ("B", oB, tb), ("C", oC, tc)):
            h_ = t_["true_hist"] & t_["valid"]
            mass_h = torch.logsumexp(o["log_q_cand"].masked_fill(~h_, -torch.inf), 2).exp().clamp_max(1 - 1e-7)
            rec[f"cond_{arm}"].append((o["log_q_target"] - torch.log1p(-mass_h)).numpy())
            outside = o["log_q_cand"].masked_fill(h_, -torch.inf)
            rec[f"npred_{arm}"].append(t_["U"].gather(1, outside.argmax(2)).numpy())
        del hist
        if s % (BATCH * 16) == 0:
            print(f"teacher forcing {s}/{n}", flush=True)
    return {k: np.concatenate(v) for k, v in rec.items()}


# ------------------------------------------------------------------ writing


@torch.no_grad()
def write(model, memory, side, page, page_marks, seg, seg_marks, start, steps, tilt=True, mask=True, use_marks=True):
    """Self-fed writing from segment position `start`. Generated runs and their
    predicted separators are fed back; when the segment fills, 16 runs slide into
    the page. Returns generated ids and separators (B, steps)."""
    B = len(seg)
    page, page_marks = page.copy(), page_marks.copy()
    seg, seg_marks = seg.copy(), seg_marks.copy()
    seg[:, start:] = PAD
    seg_marks[:, start:] = 0
    gen_seg = np.zeros(seg.shape, bool)
    gen_page = np.zeros(page.shape, bool)
    L = start
    out_ids = np.zeros((B, steps), np.int64)
    out_marks = np.zeros((B, steps), np.int64)
    for k in range(steps):
        if L == S_SEG:
            page = np.concatenate([page[:, 16:], seg[:, :16]], 1)
            page_marks = np.concatenate([page_marks[:, 16:], seg_marks[:, :16]], 1)
            gen_page = np.concatenate([gen_page[:, 16:], gen_seg[:, :16]], 1)
            seg = np.concatenate([seg[:, 16:], np.zeros((B, 16), seg.dtype)], 1)
            seg_marks = np.concatenate([seg_marks[:, 16:], np.zeros((B, 16), seg_marks.dtype)], 1)
            gen_seg = np.concatenate([gen_seg[:, 16:], np.zeros((B, 16), bool)], 1)
            L = 16
        ex = dict(page=page, page_marks=page_marks, seg=seg, seg_marks=seg_marks)
        b = batch_for(ex, np.arange(B), memory, side,
                      generated=gen_seg if mask else None, page_generated=gen_page if mask else None)
        tb = to_torch(b)
        out, pred = predict(model, tb, tilt=tilt)
        t = L - FIRST_TARGET
        w = pred[:, t].numpy()
        if tilt and use_marks:
            code = model.encode_types(torch.as_tensor(w))
            mk = model.sep(torch.cat([out["h"][:, t], code], -1)).argmax(-1).numpy()
        else:
            mk = np.zeros(B, np.int64)
        seg[:, L] = w
        seg_marks[:, L] = mk
        gen_seg[:, L] = True
        out_ids[:, k] = w
        out_marks[:, k] = mk
        L += 1
    return out_ids, out_marks


def write_rule(memory, seg, start, steps):
    hist = [list(r[:start]) for r in seg]
    out = np.zeros((len(seg), steps), np.int64)
    for k in range(steps):
        ctx = np.array([h[-3:] for h in hist])
        w = memory.count_rule(ctx)
        for i in range(len(seg)):
            hist[i].append(int(w[i]))
        out[:, k] = w
    return out


# ------------------------------------------------------------------ released visual writer


def released_writer_first(ex, side, idx, steps=3, budget=1800):
    from ilm.visual_lm.passage_selector import ALPHABET, PassageWriter
    from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text

    writer = PassageWriter("intact")
    face = writer.face
    mark_cell = {0: face.blank}
    for m, ch in MARK_CHAR.items():
        mark_cell[m] = read_text(ch, DEFAULT_FONT)[0]
    t0 = time.time()
    preds = np.zeros((len(idx), steps), np.int64)
    done = 0
    for n, e in enumerate(idx):
        if time.time() - t0 > budget:
            break
        runs = np.concatenate([ex["page"][e], ex["seg"][e][:GEN_START]])[-96:]
        marks = np.concatenate([ex["page_marks"][e], ex["seg_marks"][e][:GEN_START]])[-96:]
        cells = []
        for r, m in zip(runs, marks):
            w = side.words[r]
            if not w or any(c not in ALPHABET for c in w):
                continue
            cells.append(face.pixels(tuple(ALPHABET.index(c) + 1 for c in w)))
            cells.append(mark_cell[int(m)][None])
            if m:
                cells.append(face.blank[None])
        image = np.concatenate(cells)
        try:
            out, _ = writer.write(image, final_word=False, limit=steps)
        except ValueError:
            continue
        words, _ = face.scan(out)
        got = ["".join(ALPHABET[k - 1] for k in w) for w in words][:steps]
        for k, w in enumerate(got):
            preds[n, k] = side.index.get(w, -1)
        done += 1
    return preds, done, time.time() - t0


# ------------------------------------------------------------------ interventions


def referent_edits(ex, side, rng):
    """Rare target seen >= 2 times on the page and not among the last 3 runs; every
    occurrence (page, earlier segment, target) is replaced by a rare run of the same
    length class from the next held book."""
    idf = side.idf
    in_memory = idf[2:] < idf.max()  # types seen in at least one memory book
    med = np.median(idf[2:][in_memory])
    books = ex["book"]
    ub = np.unique(books)
    per_book = {b: np.unique(np.concatenate([ex["page"][books == b].ravel(), ex["seg"][books == b].ravel()])) for b in ub}
    cls = lambda w: 0 if len(side.words[w]) <= 4 else (1 if len(side.words[w]) <= 8 else 2)  # noqa: E731
    chosen = []
    for e in range(len(ex["seg"])):
        page, seg = ex["page"][e], ex["seg"][e]
        for j in range(FIRST_TARGET, S_SEG):
            y = seg[j]
            if idf[y] <= med or (page == y).sum() < 2 or (seg[j - 3 : j] == y).any():
                continue
            b = books[e]
            other = per_book[ub[(np.searchsorted(ub, b) + 1) % len(ub)]]
            here = set(np.concatenate([page, seg]).tolist())
            pool = [w for w in other if w > 1 and idf[w] > med and cls(w) == cls(y) and w not in here]
            if not pool:
                continue
            sub = int(pool[rng.integers(len(pool))])
            chosen.append((e, j, int(y), sub))
            break
    E = len(chosen)
    orig = {k: ex[k][[c[0] for c in chosen]].copy() for k in ("page", "page_marks", "seg", "seg_marks", "book", "donor")}
    edit = {k: v.copy() for k, v in orig.items()}
    for i, (e, j, y, sub) in enumerate(chosen):
        edit["page"][i][edit["page"][i] == y] = sub
        s = edit["seg"][i]
        s[: j + 1][s[: j + 1] == y] = sub
    return chosen, orig, edit, E


def eval_edits(models, memory, side, ex_all, chosen, orig, edit):
    res = {}
    j_t = np.array([c[1] for c in chosen]) - FIRST_TARGET
    truth_o = np.array([c[2] for c in chosen])
    truth_e = np.array([c[3] for c in chosen])
    for name, data in (("orig", orig), ("edit", edit)):
        preds = {"A": [], "B": [], "C": [], "rule": []}
        for s in range(0, len(data["seg"]), BATCH):
            idx = np.arange(s, min(len(data["seg"]), s + BATCH))
            b = batch_for(data, idx, memory, side)
            tb = to_torch(b)
            preds["A"].append(predict(models["base"], tb, tilt=False)[1].numpy())
            preds["B"].append(predict(models["aware"], tb)[1].numpy())
            # the blind twin reads its usual donor page from the full held set
            dex = dict(data)
            dex["page"] = ex_all["page"][data["donor"]]
            dex["page_marks"] = ex_all["page_marks"][data["donor"]]
            preds["C"].append(predict(models["blind"], to_torch(batch_for(dex, idx, memory, side)))[1].numpy())
            preds["rule"].append(memory.count_rule(b["ctx"].reshape(-1, 3)).reshape(len(idx), N_TARGET))
        res[name] = {k: np.concatenate(v)[np.arange(len(j_t)), j_t] for k, v in preds.items()}
    out = {}
    for arm in ("A", "B", "C", "rule"):
        o = res["orig"][arm] == truth_o
        e = res["edit"][arm] == truth_e
        out[arm] = dict(original_correct=int(o.sum()), edited_correct=int(e.sum()), both_correct=int((o & e).sum()),
                        flips=int((res["orig"][arm] != res["edit"][arm]).sum()))
    return out


def sequences_logq(model, memory, side, seqs, tilt=True):
    """Teacher-forced log q for (ids, marks, positions) with an empty page."""
    out = []
    for s in range(0, len(seqs), BATCH):
        chunk = seqs[s : s + BATCH]
        B = len(chunk)
        ex = dict(page=np.zeros((B, P_PAGE), np.int64), page_marks=np.zeros((B, P_PAGE), np.int64),
                  seg=np.zeros((B, S_SEG), np.int64), seg_marks=np.zeros((B, S_SEG), np.int64))
        for i, (ids, marks, _) in enumerate(chunk):
            ex["seg"][i, : len(ids)] = ids
            ex["seg_marks"][i, : len(ids)] = marks
        sync_buffers(model, side)
        o = model(to_torch(batch_for(ex, np.arange(B), memory, side)), tilt=tilt)["log_q_target"].detach().numpy()
        for i, (_, _, pos) in enumerate(chunk):
            out.append(np.array([o[i, p - FIRST_TARGET] for p in pos]))
    return out


def copa(models, memory, side):
    root = ET.parse(ROOT / "data/raw/ptlm/balanced-copa-dev-all.xml").getroot()
    items = {int(it.get("id")): it for it in root.findall("item")}
    pairs = [(k, k + 1000) for k in sorted(items) if k < 1000 and k + 1000 in items]

    def runs_of(text):
        return scan_text(text.lower())

    seqs, meta = [], []
    for a, b in pairs:
        for iid in (a, b):
            it = items[iid]
            prem = it.find("p").text.strip().rstrip(".")
            conn = "because" if it.get("asks-for") == "cause" else ", so"
            for alt in ("a1", "a2"):
                alt_text = it.find(alt).text.strip()
                direct_r, direct_m = runs_of(f"{prem} {conn} {alt_text}")
                alt_r, _ = runs_of(alt_text)
                if len(direct_r) > S_SEG:
                    cut = len(direct_r) - S_SEG
                    direct_r, direct_m = direct_r[cut:], direct_m[cut:]
                n_alt = len(alt_r)
                pos = list(range(len(direct_r) - n_alt, len(direct_r)))
                pos = [p for p in pos if p >= FIRST_TARGET]
                seqs.append((side.ids(direct_r), np.array(direct_m), pos))
                neut_r, neut_m = runs_of(f"{conn} {alt_text}")
                neut_ids = np.r_[[PAD, PAD], side.ids(neut_r)][-S_SEG:]
                neut_m = np.r_[[0, 0], neut_m][-S_SEG:]
                npos = list(range(len(neut_ids) - n_alt, len(neut_ids)))
                seqs.append((neut_ids, neut_m, [p for p in npos if p >= FIRST_TARGET]))
                meta.append((a, iid, alt))
    res = {}
    for arm, model, tilt in (("A", models["base"], False), ("B", models["aware"], True), ("C", models["blind"], True)):
        lq = sequences_logq(model, memory, side, seqs, tilt=tilt)
        score = {}
        for k, (pair, iid, alt) in enumerate(meta):
            d, nn_ = lq[2 * k], lq[2 * k + 1]
            m = min(len(d), len(nn_))
            score[(iid, alt)] = float(d[-m:].mean() - nn_[-m:].mean()) if m else 0.0
        correct = {}
        for a, b in pairs:
            for iid in (a, b):
                it = items[iid]
                choose = "a1" if score[(iid, "a1")] > score[(iid, "a2")] else "a2"
                tie = score[(iid, "a1")] == score[(iid, "a2")]
                correct[iid] = (not tie) and choose == f"a{it.get('most-plausible-alternative')}"
        both = sum(correct[a] and correct[b] for a, b in pairs)
        single = sum(correct.values())
        res[arm] = dict(pairs=len(pairs), both_correct=both, items_correct=single, items=2 * len(pairs))
    return res


def lambada_test(models, memory, side):
    rows = pq.read_table(ROOT / "data/raw/ptlm/lambada-test.parquet").to_pylist()
    seqs, targets, present, rule_ctx = [], [], [], []
    for r in rows:
        text = r["text"]
        runs, marks = scan_text(text)
        last_token = text.split()[-1]
        if not runs or runs[-1] != last_token or len(runs[-1]) > 23:
            continue
        ids = side.ids(runs)
        ctx_ids, ctx_marks = ids[:-1], np.array(marks[:-1])
        seg_hist = ctx_ids[-(S_SEG - 1):]
        seg_m = ctx_marks[-(S_SEG - 1):]
        page = ctx_ids[: max(0, len(ctx_ids) - (S_SEG - 1))][-P_PAGE:]
        page_m = ctx_marks[: max(0, len(ctx_ids) - (S_SEG - 1))][-P_PAGE:]
        seqs.append((page, page_m, seg_hist, seg_m, ids[-1]))
        targets.append(ids[-1])
        present.append(ids[-1] in set(ctx_ids.tolist()))
        rule_ctx.append(np.r_[[PAD] * 3, ctx_ids][-3:])
    out = {}
    preds = {"A": [], "B": [], "C": []}
    for s in range(0, len(seqs), BATCH):
        chunk = seqs[s : s + BATCH]
        B = len(chunk)
        ex = dict(page=np.zeros((B, P_PAGE), np.int64), page_marks=np.zeros((B, P_PAGE), np.int64),
                  seg=np.zeros((B, S_SEG), np.int64), seg_marks=np.zeros((B, S_SEG), np.int64))
        tpos = np.zeros(B, np.int64)
        for i, (page, pm, sh, sm, y) in enumerate(chunk):
            if len(page):
                ex["page"][i, -len(page):] = page
                ex["page_marks"][i, -len(page):] = pm
            n = len(sh)
            ex["seg"][i, :n] = sh
            ex["seg_marks"][i, :n] = sm
            ex["seg"][i, n] = y
            tpos[i] = max(n, FIRST_TARGET) - FIRST_TARGET
        for arm, model, tilt in (("A", models["base"], False), ("B", models["aware"], True), ("C", models["blind"], True)):
            sync_buffers(model, side)
            _, p = predict(model, to_torch(batch_for(ex, np.arange(B), memory, side)), tilt=tilt)
            preds[arm].append(p.numpy()[np.arange(B), tpos])
    targets = np.array(targets)
    present = np.array(present)
    rule = memory.count_rule(np.array(rule_ctx))
    for arm in ("A", "B", "C"):
        p = np.concatenate(preds[arm])
        out[arm] = dict(correct=int((p == targets).sum()), present_correct=int(((p == targets) & present).sum()),
                        absent_correct=int(((p == targets) & ~present).sum()))
    out["rule"] = dict(correct=int((rule == targets).sum()), present_correct=int(((rule == targets) & present).sum()),
                       absent_correct=int(((rule == targets) & ~present).sum()))
    out["passages"] = int(len(targets))
    out["present"] = int(present.sum())
    return out


# ------------------------------------------------------------------ pixels


def render_rows(rows, path_prefix, zf, face, mark_cells):
    """Each row: list of (run string, mark, kind) with kind 'ctx' or 'gen'; a '>' cell separates them."""
    from ilm.visual_lm.passage_selector import ALPHABET
    from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text

    arrow = read_text(">", DEFAULT_FONT)[0]
    for n, row in enumerate(rows):
        cells = []
        switched = False
        for w, m, kind in row:
            if kind == "gen" and not switched:
                cells += [face.blank, arrow, face.blank]
                switched = True
            cells += list(face.pixels(tuple(ALPHABET.index(c) + 1 for c in w)))
            cells.append(mark_cells[int(m)])
            if m:
                cells.append(face.blank)
        width = 32
        while len(cells) % width:
            cells.append(face.blank)
        grid = np.unpackbits(np.stack(cells), axis=1).reshape(-1, width, 32, 32)
        img = (1 - grid.transpose(0, 2, 1, 3).reshape(grid.shape[0] * 32, width * 32)) * 255
        buf = io.BytesIO()
        Image.fromarray(img.astype(np.uint8)).save(buf, format="PNG", optimize=True)
        zf.writestr(f"{path_prefix}_{n:03d}.png", buf.getvalue())


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    if (EVID / "results.json").exists():
        raise SystemExit("Frozen PTLM results already present")
    EVID.mkdir(parents=True, exist_ok=True)
    memory = RunMemory.load(WORK / MEMORY_FILE.get(VERSION, "memory.npz"))
    side = Side()
    ex = dict(np.load(WORK / "examples_H.npz"))
    models = {arm: load_model(arm, side) for arm in ("aware", "blind")}
    models["base"] = load_model("aware", side, version="v1")  # arm A: the untrained static base (tilt off)
    books = np.repeat(ex["book"], N_TARGET)
    tf = teacher_forced(models, ex, memory, side)
    (WORK / "eval").mkdir(exist_ok=True)
    np.savez_compressed(WORK / f"eval/teacher_forced_{VERSION}.npz", **tf)
    print(f"teacher forcing done ({time.time()-t0:.0f}s)", flush=True)
    flat = {k: v.reshape(-1) for k, v in tf.items()}
    absent = ~flat["present"]
    res = dict(targets=int(len(absent)), absent=int(absent.sum()), present=int((~absent).sum()), books=int(len(np.unique(ex["book"]))))
    # endpoint 1: blind minus aware log-loss on absent targets (nats/target)
    res["primary_absent_logloss_C_minus_B"] = boot_mean(flat["lq_B"] - flat["lq_C"], books, absent)
    res["absent_logloss_C_minus_B_present"] = boot_mean(flat["lq_B"] - flat["lq_C"], books, ~absent)
    for arm in ("A", "B", "C"):
        res[f"logloss_{arm}"] = {k: boot_mean(-flat[f"lq_{arm}"], books, m) for k, m in (("all", None), ("absent", absent), ("present", ~absent))}
    res["logloss_A_minus_B_absent"] = boot_mean(flat["lq_B"] - flat["lq_A"], books, absent)
    res["page_use_all_C_minus_B"] = boot_mean(flat["lq_B"] - flat["lq_C"], books)
    res["absent_conditioned_C_minus_B"] = boot_mean(flat["cond_B"] - flat["cond_C"], books, absent)
    res["absent_conditioned_logloss"] = {a: boot_mean(-flat[f"cond_{a}"], books, absent) for a in ("A", "B", "C")}
    res["absent_exact_among_non_history"] = {a: int((flat[f"npred_{a}"] == flat["target"])[absent].sum()) for a in ("A", "B", "C")}
    # endpoint 2: exact top-1
    correct = {a: flat[f"pred_{a}"] == flat["target"] for a in ("A", "B", "C")}
    correct["rule"] = flat["rule"] == flat["target"]
    res["exact"] = {a: {k: dict(correct=int(c[m].sum()) if m is not None else int(c.sum()), **boot_mean(c.astype(float), books, m))
                        for k, m in (("all", None), ("absent", absent), ("present", ~absent))} for a, c in correct.items()}
    res["exact_B_minus_A_absent"] = boot_mean(correct["B"].astype(float) - correct["A"].astype(float), books, absent)
    res["exact_B_minus_rule_all"] = boot_mean(correct["B"].astype(float) - correct["rule"].astype(float), books)
    res["exact_B_minus_C_absent"] = boot_mean(correct["B"].astype(float) - correct["C"].astype(float), books, absent)
    # endpoint 3: teacher-forced conditional accuracy and coherence
    res["coherence_teacher_forced"] = {}
    for a, c in correct.items():
        c2 = c.reshape(-1, N_TARGET)
        first, nxt = c2[:, :-1].ravel(), c2[:, 1:].ravel()
        cond = (first & nxt).sum() / max(first.sum(), 1)
        base = c.mean()
        res["coherence_teacher_forced"][a] = dict(p=float(base), p_next_given_correct=float(cond), kappa=float(cond / base))
    sep_b = flat["sep_B"] == ex["seg_marks"][:, FIRST_TARGET:].reshape(-1)
    res["separator_accuracy_B_teacher_forced"] = float(sep_b[flat["inC_B"]].mean())
    print(json.dumps({k: res[k] for k in ("primary_absent_logloss_C_minus_B", "exact_B_minus_A_absent")}), flush=True)

    # endpoint 4: self-fed writing, 3 runs from position 16
    refs = ex["seg"][:, GEN_START : GEN_START + 3]
    gen = {}
    for arm, model, tilt, src in (("A", models["base"], False, None), ("B", models["aware"], True, None), ("C", models["blind"], True, ex["donor"])):
        ids, marks = [], []
        for s in range(0, len(ex["seg"]), BATCH):
            idx = np.arange(s, min(len(ex["seg"]), s + BATCH))
            pg = ex["page"][idx] if src is None else ex["page"][src[idx]]
            pm = ex["page_marks"][idx] if src is None else ex["page_marks"][src[idx]]
            i, m = write(model, memory, side, pg, pm, ex["seg"][idx], ex["seg_marks"][idx], GEN_START, 3, tilt=tilt)
            ids.append(i)
            marks.append(m)
        gen[arm] = (np.concatenate(ids), np.concatenate(marks))
        print(f"self-fed {arm} ({time.time()-t0:.0f}s)", flush=True)
    gen["rule"] = (write_rule(memory, ex["seg"], GEN_START, 3), None)
    res["self_fed"] = {}
    eb = ex["book"]
    first_absent = ~np.array([refs[i, 0] in set(np.r_[ex["page"][i], ex["seg"][i][:GEN_START]].tolist()) for i in range(len(refs))])
    for a, (ids, marks) in gen.items():
        ok = ids == refs
        one, two, three = ok[:, 0], ok[:, 0] & ok[:, 1], ok[:, 0] & ok[:, 1] & ok[:, 2]
        d = dict(first=int(one.sum()), first_absent=int((one & first_absent).sum()), two=int(two.sum()), three=int(three.sum()),
                 prefixes=int(len(ok)), first_rate=boot_mean(one.astype(float), eb),
                 kappa=float((two.mean() / max(one.mean(), 1e-12)) / max(one.mean(), 1e-12)))
        if marks is not None and a != "A":
            d["separator_exact"] = int((marks == ex["seg_marks"][:, GEN_START : GEN_START + 3]).all(1).sum())
        res["self_fed"][a] = d
    res["self_fed_first_absent_prefixes"] = int(first_absent.sum())
    np.savez_compressed(WORK / f"eval/self_fed_{VERSION}.npz", **{f"{a}_ids": v[0] for a, v in gen.items()})

    # released visual writer on the same 3-run prefixes (CPU budget 30 min)
    try:
        rel, done, secs = released_writer_first(ex, side, np.arange(len(ex["seg"])))
        ok = rel[:done] == refs[:done]
        res["released_writer"] = dict(prefixes=int(done), seconds=round(secs, 1), first=int(ok[:, 0].sum()),
                                      first_rate_same_prefixes_B=float((gen["B"][0][:done, 0] == refs[:done, 0]).mean()),
                                      first_absent=int((ok[:, 0] & first_absent[:done]).sum()),
                                      two=int((ok[:, 0] & ok[:, 1]).sum()), three=int(ok.all(1).sum()))
    except Exception as err:  # reported, not hidden
        res["released_writer"] = dict(error=repr(err))
    print(f"released writer ({time.time()-t0:.0f}s): {res['released_writer']}", flush=True)

    # free 30-run continuations with provenance labels and repetition
    first2 = np.concatenate([np.flatnonzero(ex["book"] == b)[:2] for b in np.unique(ex["book"])])[:128]
    from ilm.visual_lm.passage_selector import Print
    from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text

    face = Print()
    mark_cells = {0: face.blank, **{m: read_text(ch, DEFAULT_FONT)[0] for m, ch in MARK_CHAR.items()}}
    free = {}
    zf = zipfile.ZipFile(EVID / "outputs.zip", "w", zipfile.ZIP_DEFLATED)
    for arm, model, tilt, src, mask in (("A", models["base"], False, None, True), ("B", models["aware"], True, None, True),
                                        ("C", models["blind"], True, ex["donor"], True), ("B_mask_off", models["aware"], True, None, False)):
        pg = ex["page"][first2] if src is None else ex["page"][src[first2]]
        pm = ex["page_marks"][first2] if src is None else ex["page_marks"][src[first2]]
        ids_all, marks_all = [], []
        for s in range(0, len(first2), BATCH):
            sl = slice(s, s + BATCH)
            i, m = write(model, memory, side, pg[sl], pm[sl], ex["seg"][first2][sl], ex["seg_marks"][first2][sl], GEN_START, 30,
                         tilt=tilt, mask=mask)
            ids_all.append(i)
            marks_all.append(m)
        ids, marks = np.concatenate(ids_all), np.concatenate(marks_all)
        source = [set(np.r_[ex["page"][e], ex["seg"][e][:GEN_START]].tolist()) for e in first2]
        copied = np.array([[w in source[r] for w in ids[r]] for r in range(len(ids))])
        memory_known = ids < len(memory.unigram)
        rep = []
        for r in range(len(ids)):
            tri = [tuple(ids[r, k : k + 3]) for k in range(len(ids[r]) - 2)]
            rep.append(sum(t in tri[:k] for k, t in enumerate(tri)) / max(1, len(tri)))
        free[arm] = dict(prefixes=int(len(ids)), copied=float(copied.mean()), from_memory_only=float((~copied & memory_known).mean()),
                         spelled=float((~copied & ~memory_known).mean()), repeated_trigram_rate=float(np.mean(rep)),
                         distinct_run_rate=float(np.mean([len(set(r)) / len(r) for r in ids])))
        rows = []
        for r, e in enumerate(first2):
            ctx = [(side.words[w], m, "ctx") for w, m in zip(ex["seg"][e][4:GEN_START], ex["seg_marks"][e][4:GEN_START])]
            rows.append(ctx + [(side.words[w], m, "gen") for w, m in zip(ids[r], marks[r])])
        render_rows(rows, f"free30/{arm}", zf, face, mark_cells)
        text = ["".join(f"{w}{MARK_CHAR.get(int(m), ' ')} " for w, m in zip([side.words[x] for x in ids[r]], marks[r])) for r in range(len(ids))]
        zf.writestr(f"free30/{arm}.json", json.dumps(dict(examples=first2.tolist(), text=text), indent=1))
        print(f"free writing {arm}: {free[arm]} ({time.time()-t0:.0f}s)", flush=True)
    # 3-run self-fed outputs as pixels for the first 64 prefixes of each arm
    for a, (ids, marks) in gen.items():
        rows = []
        for e in range(64):
            ctx = [(side.words[w], m, "ctx") for w, m in zip(ex["seg"][e][4:GEN_START], ex["seg_marks"][e][4:GEN_START])]
            mk = marks[e] if marks is not None else np.zeros(3, np.int64)
            rows.append(ctx + [(side.words[w], m, "gen") for w, m in zip(ids[e], mk)])
        render_rows(rows, f"self_fed3/{a}", zf, face, mark_cells)
    zf.close()
    res["free_writing_30"] = free

    # endpoint 5: referent edits
    chosen, orig, edit, E = referent_edits(ex, side, np.random.default_rng(3))
    res["referent_edits"] = dict(pairs=E, **eval_edits(models, memory, side, ex, chosen, orig, edit))
    print(f"referent edits: {res['referent_edits']} ({time.time()-t0:.0f}s)", flush=True)
    # endpoint 6: Balanced COPA
    res["balanced_copa"] = copa(models, memory, side)
    print(f"COPA: {res['balanced_copa']} ({time.time()-t0:.0f}s)", flush=True)
    # endpoint 7: LAMBADA test
    res["lambada_test"] = lambada_test(models, memory, side)
    print(f"LAMBADA: {res['lambada_test']} ({time.time()-t0:.0f}s)", flush=True)

    res["seconds"] = round(time.time() - t0, 1)
    res["memory_bytes"] = memory.nbytes()
    res["parameters"] = sum(p.numel() for p in models["aware"].parameters())
    (EVID / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
