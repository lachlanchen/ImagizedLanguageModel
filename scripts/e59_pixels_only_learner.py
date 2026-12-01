"""E59 (references/pixels_only_learner_protocol.md): a language learned from page
images alone. The learner is given lines of print as images and no character code.
It groups runs of ink into forms with the eye, cuts a touching piece into two forms it
knows, takes the signs between word gaps as words, and builds the count system over
its signs and over its words, joined word by word. The same learner given the text is
the comparison. Labels (which characters a run of ink holds) are used only to measure.

  e59_pixels_only_learner.py <face number>   one face, saved to partial_<n>.json
  e59_pixels_only_learner.py                 assemble result.json
"""

import collections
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
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import Reader  # noqa: E402

EVID = ROOT / "references/evidence/e59_pixels_only_learner"
FONTS = ROOT / "data/fonts/latin7"
FACES = [("Piazzolla", "Piazzolla[opsz,wght].ttf", "serif"), ("Wix Madefor Text", "WixMadeforText[wght].ttf", "sans")]
N_TRAIN, N_TEST, WIDTH, SIZE, ALIKE, SPLIT, SEEN, SHARE = 2 ** 20, 2 ** 17, 64, 28, 0.97, 0.95, 3, 0.3


def wrap(text, width=WIDTH):
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w) if cur else w
    if cur:
        out.append(cur)
    return out


def look_at(t, font):
    """One line: its pieces (cells and raw strips), the gap before each (-1 at the line's start), and, for measuring only, the characters each piece holds."""
    im = lines.render_line(t, font)
    R = lines.atoms(im, wide=10 ** 9)
    lab = [[] for _ in R]
    for i, c in enumerate(t):
        if c == " ":
            continue
        x0, x1 = 3 + font.getlength(t[:i]), 3 + font.getlength(t[: i + 1])
        ov = [max(0.0, min(b, x1) - max(a, x0)) for a, b in R]
        lab[int(np.argmax(ov)) if max(ov) > 0 else int(np.argmin([abs((a + b) / 2 - (x0 + x1) / 2) for a, b in R]))].append(i)
    return ([lines.centred(im[:, a:b]) for a, b in R], [im[:, a:b].copy() for a, b in R], [-1] + [R[j][0] - R[j - 1][1] for j in range(1, len(R))],
            ["".join(t[i] for i in L) for L in lab])


def gather(texts, font, keep_raw):
    C, RAW, G, L = [], [], [], []
    for t in texts:
        c, raw, g, lab = look_at(t, font)
        C += c
        G += g
        L += lab
        if keep_raw:
            RAW += raw
    return np.stack(C), RAW, np.asarray(G), L


def cluster(eye, cells, reps=None, grow=True, chunk=8192):
    """Forms: a piece joins the form it is most like, if at ALIKE or more; otherwise it starts one. Returns (form of each piece, descriptions, first piece of each form)."""
    R = [] if reps is None else list(reps)
    form, first = np.full(len(cells), -1, np.int64), []
    for s in range(0, len(cells), chunk):
        seen = eye.look(cells[s : s + chunk])
        ok = np.zeros(len(seen), bool)
        if R:
            best = eye.match(seen, torch.stack(R)).max(1)
            ok = (best.values >= ALIKE).numpy()
            form[s : s + chunk][ok] = best.indices.numpy()[ok]
        if grow:
            base = len(R)
            for a in np.flatnonzero(~ok):
                j = -1
                if len(R) > base:
                    m = eye.match(seen[a : a + 1], torch.stack(R[base:]))[0]
                    k = int(m.argmax())
                    j = base + k if float(m[k]) >= ALIKE else -1
                if j < 0:
                    R.append(seen[a])
                    first.append(s + a)
                    j = len(R) - 1
                form[s + a] = j
    return form, R, first


def cut_touching(eye, R, first, RAW, size):
    """parts[f] = (g, h): form f is forms g and h side by side."""
    K = len(R)
    width = np.array([RAW[i].shape[1] for i in first])
    Rt, solid, parts = torch.stack(R), np.zeros(K, bool), {}
    for f in np.argsort(width, kind="stable"):
        strip = RAW[first[f]]
        w = strip.shape[1]
        cand = np.flatnonzero(solid & (width < w) & (size >= SEEN))
        if w < 8 or len(cand) < 2:
            solid[f] = True
            continue
        xs = list(range(3, w - 2))
        halves = np.stack([lines.centred(strip[:, :x]) for x in xs] + [lines.centred(strip[:, x:]) for x in xs])
        M = eye.match(eye.look(halves), Rt[torch.as_tensor(cand)]).numpy()
        left, right = M[: len(xs)], M[len(xs) :]
        both = np.minimum(left.max(1), right.max(1))
        k = int(both.argmax())
        if both[k] >= SPLIT:
            parts[int(f)] = (int(cand[left[k].argmax()]), int(cand[right[k].argmax()]))
        else:
            solid[f] = True
    return parts


def bits_of(system, ids):
    f = system._features(ids)
    p, k = system._copy_features(ids)
    return system._bits(f, p, k).reshape(-1)


def two_layers(sign_train, word_train, sign_test, word_test, n_signs, space, chars_per_word):
    """Build both systems on the training streams; score the test stream word by word. Returns bits per character for signs alone and joined."""
    cut = int(len(sign_train) * 0.9)
    signs = Reader.build(sign_train[:cut], [str(i) for i in range(n_signs)], sign_train[cut:], copy=True, log=lambda m: None)
    vocab = {}
    for w in word_train:
        vocab.setdefault(w, len(vocab))
    new = len(vocab)
    wid = lambda W: np.asarray([vocab.get(w, new) for w in W], np.int64)
    wt = wid(word_train)
    wc = int(len(wt) * 0.9)
    words = Reader.build(wt[:wc], [str(i) for i in range(new + 1)], wt[wc:], copy=True, log=lambda m: None)
    sb = bits_of(signs, np.r_[space, sign_test])
    wb = bits_of(words, np.r_[wid(word_test[:1]), wid(word_test)])
    ends = np.flatnonzero(sign_test == space)
    starts = np.r_[0, ends[:-1] + 1]
    n = min(len(ends), len(wb), len(word_test))
    ok = ends[:n] < len(sb)
    cs = np.concatenate([[0], np.cumsum(sb)])
    sign_route = (cs[np.minimum(ends[:n] + 1, len(sb))] - cs[starts[:n]])[ok]
    known = (wid(word_test)[:n] != new)[ok]
    joined = -np.log2((1 - SHARE) * np.where(known, 2.0 ** (-wb[:n][ok]), 0.0) + SHARE * 2.0 ** (-sign_route))
    chars = float(np.asarray(chars_per_word, np.float64)[:n][ok].sum())
    return dict(words=int(ok.sum()), characters=int(chars), distinct_words=new, new_words=float((~known).mean()), signs_alone=float(sign_route.sum() / chars), joined=float(joined.sum() / chars)), ok, n


def run(k):
    torch.set_num_threads(2)
    name, file, kind = FACES[k]
    t0 = time.time()
    log = lambda *m: print(name, *m, round(time.time() - t0), "s", flush=True)
    font = ImageFont.truetype(str(FONTS / file), SIZE)
    eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
    tr = wrap(e47.text_of("train")[:N_TRAIN].replace("\n", " "))
    te = wrap(e47.text_of("test")[:N_TEST].replace("\n", " "))
    C, RAW, G, L = gather(tr, font, True)
    log("pieces", len(C))
    form, R, first = cluster(eye, C)
    K = len(R)
    del C
    size = np.bincount(form, minlength=K)
    log("forms", K)
    parts = cut_touching(eye, R, first, RAW, size)
    del RAW
    log("forms cut in two", len(parts))
    spell = lambda f: (spell(parts[f][0]) + spell(parts[f][1])) if f in parts else (f,)
    gap = lines.space_gap_mixture(G[G >= 0], cap=97)
    SPACE, UNKNOWN = K, K + 1

    def streams(form, G, L):
        """The learner's stream (signs, each word followed by a gap), its words, and for measuring: per sign its label and whether a gap stands before it, per word its true characters."""
        s, words, cur, labels, flags, chars = [], [], [], [], [], []
        for f, g, lab in zip(form, G, L):
            wide = g < 0 or g > gap
            if wide and cur:
                words.append(tuple(cur))
                cur = []
                s.append(SPACE)
                chars.append(0)
            if not chars:
                chars.append(0)
            u = spell(int(f)) if f >= 0 else (UNKNOWN,)
            per = list(lab) if len(lab) == len(u) else [lab] + [""] * (len(u) - 1)  # a piece's characters, one to a sign where they pair off
            for i, (x, c) in enumerate(zip(u, per)):
                s.append(x)
                cur.append(x)
                labels.append(c)
                flags.append(bool(wide and i == 0))
            chars[-1] += len(lab)
        if cur:
            words.append(tuple(cur))
            s.append(SPACE)
        return np.asarray(s, np.int64), words, labels, flags, [c + 1 for c in chars]

    s_tr, w_tr, lab_tr, fl_tr, _ = streams(form, G, L)
    C2, _, G2, L2 = gather(te, font, False)
    form2, _, _ = cluster(eye, C2, reps=R, grow=False)
    s_te, w_te, lab_te, fl_te, ch_te = streams(form2, G2, L2)
    log("streams")
    # measuring: purity, and the table from signs to characters
    by = collections.defaultdict(collections.Counter)
    for f, lab in zip(form, L):
        by[int(f)][lab] += 1
    purity = float(np.mean([by[int(f)].most_common(1)[0][0] == lab for f, lab in zip(form, L)]))
    table = collections.defaultdict(collections.Counter)
    for x, fl, lab in zip(s_tr[s_tr != SPACE], fl_tr, lab_tr):
        table[(int(x), fl)][lab] += 1
    side = 0.0
    for x, fl, lab in zip(s_te[s_te != SPACE], fl_te, lab_te):
        c = table.get((int(x), fl), {})
        tot, n = sum(c.values()), c.get(lab, 0)
        side += -np.log2(n / (tot + 1)) if n else np.log2(tot + 1) + 8 * len(lab) + 1
    true_spaces = sum(t.count(" ") + 1 for t in te)
    pixels, ok, n = two_layers(s_tr, w_tr, s_te, w_te, K + 2, SPACE, ch_te)
    log("learner from images scored")
    # the same learner given the text
    alphabet = sorted(set("".join(tr)) | {" "})
    ix = {c: i for i, c in enumerate(alphabet)}
    enc = lambda T: np.asarray([ix.get(c, len(alphabet)) for t in T for c in t + " "], np.int64)
    words_of = lambda T: [w for t in T for w in t.split(" ")]
    text, _, _ = two_layers(enc(tr), words_of(tr), enc(te), words_of(te), len(alphabet) + 1, ix[" "], [len(w) + 1 for w in words_of(te)])
    res = dict(face=name, file=file, kind=kind, training_characters=int(sum(len(t) + 1 for t in tr)), training_lines=len(tr), test_lines=len(te), pieces=int(len(form)), forms=K, forms_cut_in_two=len(parts),
               pieces_in_cut_forms=int(size[list(parts)].sum()) if parts else 0, purity=purity, unknown_test_pieces=float((form2 < 0).mean()), word_gap=float(gap),
               word_gaps_found=int((s_te == SPACE).sum()), true_word_gaps=int(true_spaces), from_images=pixels, table_bits_per_character=float(side / pixels["characters"]),
               from_images_with_table=float(pixels["joined"] + side / pixels["characters"]), from_text=text, seconds=round(time.time() - t0))
    return res


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        k = int(sys.argv[1])
        partial = EVID / f"partial_{k}.json"
        if not partial.exists():
            res = run(k)
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print(json.dumps(res, indent=1))
        return
    F = [json.loads((EVID / f"partial_{k}.json").read_text()) for k in range(len(FACES))]
    gap = lambda r: r["from_images"]["joined"] - r["from_text"]["joined"]
    P = dict(alphabet_found=bool(all(r["purity"] >= 0.99 for r in F)), loses_little=bool(all(gap(r) <= 0.10 for r in F)), with_table_within=bool(all(r["from_images_with_table"] - r["from_text"]["joined"] <= 0.30 for r in F)),
             two_layers_help=bool(all(r["from_images"]["signs_alone"] - r["from_images"]["joined"] >= 0.08 for r in F)), serif_loses_more=bool(gap(F[0]) > gap(F[1])))
    fetched = json.loads((FONTS / "fetched.json").read_text())
    res = dict(protocol="references/pixels_only_learner_protocol.md", alike=ALIKE, split=SPLIT, seen=SEEN, share_sign_route=SHARE, size=SIZE, fonts=fetched, faces={r["face"]: r for r in F}, loss_against_text={r["face"]: gap(r) for r in F},
               predictions=P, decisions=dict(learned_from_page_images_alone=bool(P["alphabet_found"] and P["loses_little"] and P["two_layers_help"])))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(loss_against_text=res["loss_against_text"], predictions=P, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    main()
