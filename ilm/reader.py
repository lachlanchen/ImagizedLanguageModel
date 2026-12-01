"""The count reader as one tool: build it from text in any script, score held text,
write a continuation, and go from a page image to a page image.

    python3 -m ilm.reader build --text corpus.txt --copy --out models/reader_x
    python3 -m ilm.reader build --stream data/zh_glyph/train_extended.npy --omega data/zh_glyph/omega.json \
                                --dev data/zh_glyph/dev.npy --chars 67108864 --out data/reader_zh_2p26
    python3 -m ilm.reader score --model models/reader_zh --text held.txt
    python3 -m ilm.reader write --model models/reader_zh --prompt "..." --chars 120 --png page.png
    python3 -m ilm.reader read  --model models/reader_zh --image page.png --chars 120 --png next.png

The model is the system of experiment E14: modified Kneser-Ney counts of orders
one to four over characters, a recency-weighted cache of the page, and exact-match
copying of what followed the longest earlier occurrence of the last one to three
characters, mixed with seven weights fitted by EM. No gradient step is taken.
With `build --page-image` the counts are tilted by a picture of what the page is
about (experiment E34). With `build --copy` the model also keeps its training text and proposes what
followed the longest match (4 to 24 characters) of the recent text anywhere in it
(experiment E31), found through a suffix array that is rebuilt when first needed.
`read` cuts a page image into cells, reads them in any typeface with the reading
eye (`ilm/eye.py`, nothing trained) and its own sense of what fits, and continues
the page in pixels.
"""

import argparse
import json
import lzma
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm import page_image  # noqa: E402
from ilm.suffix_memory import EDGES, SuffixMemory, window_contexts  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory, _Table  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase, dense_kn  # noqa: E402

FONT, FONT_INDEX, CELL, CTX, PIECE = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2, 32, 64, 2 ** 21
OTHER = "￼"
COPY_MIN, COPY_MAX = 4, 24


class Reader:
    def __init__(self, vocab, mem, par, info=None, text=None, copy=None, cache=None, page=None):
        self.vocab, self.mem, self.par, self.info = vocab, mem, par, info or {}
        self.index = {c: i for i, c in enumerate(vocab)}
        self.base = CountBase(mem, len(vocab), par)
        self.text, self.copy, self._suffix, self._cache = text, copy, None, cache  # the copy memory (E31), if kept
        self._cells, self._eye = None, None
        self.topic = page  # the page image (E34): dict(anchor, table, lam), if kept
        if page is not None:
            self._aidx = -np.ones(len(vocab), np.int64)
            self._aidx[page["anchor"]] = np.arange(len(page["anchor"]))

    # ---------------------------------------------------------------- building
    @classmethod
    def build(cls, ids, vocab, dev_ids, prune=False, copy=False, page=False, log=print):
        t0, c0 = time.time(), time.process_time()
        books = [np.asarray(ids[a : a + PIECE]).astype(np.int64) + 2 for a in range(0, len(ids), PIECE)]
        mem = RunMemory.build_chunked(books, len(vocab) + 2, chunk=1).modified_kn(prune_orders=(4, 3) if prune else ())
        build_cpu = time.process_time() - c0
        log(f"memory: {len(ids):,} characters, {mem.model_nbytes() / 2 ** 20:.0f} MB, {build_cpu:.0f} CPU-s")
        par = e14.fit(e14.features(mem, np.asarray(dev_ids).astype(np.int64)), len(vocab))
        info = dict(training_characters=int(len(ids)), vocabulary=len(vocab), pruned=bool(prune), memory_bytes=int(mem.model_nbytes()),
                    build_cpu_seconds=round(build_cpu, 1), fit_cpu_seconds=round(time.process_time() - c0 - build_cpu, 1),
                    development_bits=float(par["dev_bits"]) if "dev_bits" in par else None, wall_seconds=round(time.time() - t0, 1))
        r = cls(vocab, mem, par, info)
        dev = np.asarray(dev_ids).astype(np.int64)
        if page:
            c1 = time.process_time()
            whole = np.asarray(ids).astype(np.int64)
            anchor, T = page_image.topic_table(e14.windows(whole), len(vocab))
            T = np.clip(np.round(T / 0.05), -127, 127).astype(np.int8).astype(np.float32) * 0.05  # as it will be stored
            feat = e14.features(mem, dev)
            _, tilts = page_image.tilted(mem, e14.windows(dev), len(vocab), anchor, T, page_image.LAMBDAS)
            fits = {lam: e14.fit(dict(feat, kn=tilts[lam]), len(vocab)) for lam in page_image.LAMBDAS}
            lam = min(fits, key=lambda k: fits[k]["dev_bits"])
            if fits[lam]["dev_bits"] < par["dev_bits"]:  # kept only if it reads development text better
                r = cls(vocab, mem, fits[lam], info, page=dict(anchor=anchor, table=T, lam=float(lam)))
                info.update(page_image_lambda=float(lam), page_image_anchors=int(len(anchor)), development_bits_with_page_image=float(fits[lam]["dev_bits"]),
                            page_image_cpu_seconds=round(time.process_time() - c1, 1), wall_seconds=round(time.time() - t0, 1))
                log(f"page image: lambda {lam:g}, development bits {fits[lam]['dev_bits']:.3f}")
        if copy:
            c1 = time.process_time()
            r.text = np.asarray(ids).astype(np.int32)
            feat = r._features(dev)
            prob, kind = r._copy_features(dev)
            r.copy = r._copy_fit(feat, prob, kind)
            info.update(copy_memory_bytes=int(r.suffix().nbytes()), copy_cpu_seconds=round(time.process_time() - c1, 1),
                        development_bits_with_copy=float(r._bits(feat, prob, kind).mean()), wall_seconds=round(time.time() - t0, 1))
            log(f"copy memory: {info['copy_memory_bytes'] / 2 ** 20:.0f} MB, development bits {info['development_bits_with_copy']:.3f}")
        return r

    def _features(self, ids):
        """E14's features of a stream, with the count memory's probabilities tilted by the page image if the model has one."""
        feat = e14.features(self.mem, ids)
        if self.topic is not None:
            _, tilts = page_image.tilted(self.mem, e14.windows(ids), len(self.vocab), self.topic["anchor"], self.topic["table"], (self.topic["lam"],))
            feat["kn"] = tilts[self.topic["lam"]]
        return feat

    # ---------------------------------------------------------------- copy memory
    def suffix(self):
        if self._suffix is None:
            sa = None
            if self._cache is not None and self._cache.exists():
                sa = np.load(self._cache)
                sa = sa if len(sa) == len(self.text) else None
            self._suffix = SuffixMemory(self.text, depth=COPY_MAX + 2, sa=sa)
            if sa is None and self._cache is not None:
                try:
                    np.save(self._cache, self._suffix.sa)
                except OSError:
                    pass
        return self._suffix

    def _copy_features(self, ids):
        """For every target of the stream: the share of the longest match's followers
        that are the target, and the class of the match length."""
        W = e14.windows(ids)
        ctx, y = window_contexts(W, COPY_MAX)
        length, count, follow = self.suffix().longest(ctx, y, min_len=COPY_MIN)
        prob = np.where(count > 0, follow / np.maximum(count, 1), 0.0)
        return prob.reshape(len(W), -1), np.searchsorted(np.array(EDGES), length, side="right").reshape(len(W), -1)

    def _columns(self, feat, prob, m, k, c):
        a0 = (1 - self.par["eps"]) * feat["kn"][m] + self.par["eps"] / len(self.vocab)
        cols = [a0, feat["cache"][self.par["rho"]][m]]
        if k > 0:
            cols.append(feat["ind"][m])
        if c > 0:
            cols.append(prob[m])
        return np.stack(cols, 1)

    def _copy_fit(self, feat, prob, kind):
        """EM weights for each pair (page match 0-3, corpus match class); a pair with
        fewer than 50 development targets keeps the page-only weights."""
        out = {}
        for k in range(4):
            for c in range(len(EDGES) + 1):
                m = (feat["klen"] == k) & (kind == c)
                w = e14.em(self._columns(feat, prob, m, k, c)) if m.sum() >= 50 else self.par["weights"][k]
                out[f"{k},{c}"] = [float(x) for x in w]
        return out

    def _bits(self, feat, prob, kind):
        q = np.zeros(feat["kn"].shape)
        for k in range(4):
            for c in range(len(EDGES) + 1):
                m = (feat["klen"] == k) & (kind == c)
                if m.any():
                    w = np.asarray(self.copy[f"{k},{c}"])
                    q[m] = self._columns(feat, prob, m, k, c)[:, : len(w)] @ w
        return -np.log2(q).reshape(-1)

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        m = self.mem  # only what prediction needs: the three count tables and the unigram
        d = dict(discount=np.array(m.d), tokens=np.array(m.tokens), vocab_size=np.array(m.vocab_size), unigram=m.unigram,
                 top_unigram=m.top_unigram)
        for name in ("t4", "t3", "t2"):
            d.update(getattr(m, name).arrays(name))
        np.savez_compressed(out / "memory.npz", **d)
        (out / "vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False))
        par = dict(self.par, weights={str(k): list(map(float, v)) for k, v in self.par["weights"].items()})
        meta = dict(mixture=par, info=self.info)
        if self.copy is not None:
            meta["copy"] = self.copy
            dtype = "<u2" if len(self.vocab) <= 65536 else "<u4"
            (out / "text.xz").write_bytes(lzma.compress(self.text.astype(dtype).tobytes(), preset=6))
            meta["text_dtype"] = dtype
        if self.topic is not None:
            meta["page_image"] = dict(lam=self.topic["lam"], step=0.05)
            np.savez_compressed(out / "page.npz", anchor=self.topic["anchor"].astype(np.int32), table=np.round(self.topic["table"] / 0.05).astype(np.int8))
        (out / "params.json").write_text(json.dumps(meta, indent=1) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "params.json").read_text())
        par = meta["mixture"]
        par["weights"] = {int(k): v for k, v in par["weights"].items()}
        d = np.load(path / "memory.npz")
        m = RunMemory(float(d["discount"]))
        m.tokens, m.vocab_size, m.unigram, m.top_unigram = int(d["tokens"]), int(d["vocab_size"]), d["unigram"], d["top_unigram"]
        for name in ("t4", "t3", "t2"):
            setattr(m, name, _Table.from_arrays(d, name))
        text = None
        if "copy" in meta:
            text = np.frombuffer(lzma.decompress((path / "text.xz").read_bytes()), meta["text_dtype"]).astype(np.int32)
        page = None
        if "page_image" in meta:
            z = np.load(path / "page.npz")
            page = dict(anchor=z["anchor"].astype(np.int64), table=z["table"].astype(np.float32) * meta["page_image"]["step"], lam=meta["page_image"]["lam"])
        return cls(json.loads((path / "vocab.json").read_text()), m, par, meta["info"], text, meta.get("copy"), path / "suffix_cache.npy", page)

    # ---------------------------------------------------------------- language
    def encode(self, text):
        return np.array([self.index.get(c, 0) for c in text], np.int64)

    def decode(self, ids):
        return "".join(self.vocab[i] if self.vocab[i] != OTHER else "�" for i in ids)

    def next_distribution(self, history):
        """Probability of every character after `history` (ids); the last 64 are used."""
        h = np.asarray(history[-CTX:], np.int64)
        j, n = len(h), 1
        base = self.base
        S = h + 2
        ctx = np.array([[S[j - k] if j - k >= 0 else BOS for k in (3, 2, 1)]])
        B = dense_kn(base.mem, ctx, base.n)[0].astype(np.float64)
        if self.topic is not None and j >= page_image.NEAR:
            B = page_image.tilt_one(B, h[: j - page_image.NEAR + 1], self.topic["anchor"], self._aidx, self.topic["table"], self.topic["lam"])
        B = (1 - base.eps) * B + base.eps / base.n
        k, match = 0, np.zeros(0, np.int64)
        for length in (1, 2, 3):
            if j < length + 1:
                break
            tail = h[j - length :]
            pos = [i for i in range(length, j) if (h[i - length : i] == tail).all()]
            if not pos:
                break
            k, match = length, np.array(pos)
        c, count, followers = 0, 0, None
        if self.copy is not None and j >= COPY_MIN:
            length, count, followers = self.suffix().propose(h[::-1][:COPY_MAX], COPY_MIN)
            c = int(np.searchsorted(np.array(EDGES), length, side="right"))
        wk = np.asarray(base.w[k] if self.copy is None else self.copy[f"{k},{c}"], np.float64)
        w = np.zeros(4)
        w[:2] = wk[:2]
        if k > 0:
            w[2] = wk[2]
        if c > 0 and len(wk) > 2 + (k > 0):
            w[3] = wk[2 + (k > 0)]
        B *= w[0]
        if j:
            wts = base.rho ** (j - 1 - np.arange(j)).astype(np.float64)
            np.add.at(B, h, w[1] * wts / wts.sum())
        else:
            B /= max(w[0], 1e-12)
        if len(match):
            np.add.at(B, h[match], w[2] / len(match))
        if w[3] > 0 and count:
            np.add.at(B, followers, w[3] / count)
        return B / B.sum()

    def score(self, text):
        ids = self.encode(text)
        feat = self._features(ids)
        bits = e14.apply(feat, self.par, len(self.vocab)) if self.copy is None else self._bits(feat, *self._copy_features(ids))
        return dict(characters=int(bits.size), bits_per_character=float(bits.mean()), unknown_characters=int((ids == 0).sum()))

    def write(self, prompt, n, temperature=0.8, top_p=0.9, seed=0, no_repeat=4, max_copy=12):
        """Continue `prompt` by n characters. Copying from the page can lock free
        writing into a loop, so no run of `no_repeat` characters is written twice
        (the usual decoding rule; 0 turns it off). A model that keeps its training
        text would otherwise recite it, so no run of more than `max_copy` characters
        is taken from the training text (0 turns that off)."""
        rng = np.random.default_rng(seed)
        ids = list(self.encode(prompt))
        start, seen = len(ids), {}
        for _ in range(n):
            p = self.next_distribution(ids)
            p[0] = 0.0  # never write the unknown mark
            if no_repeat and len(ids) - start >= no_repeat - 1:
                for banned in seen.get(tuple(ids[len(ids) - no_repeat + 1 :]), ()):
                    p[banned] = 0.0
            if max_copy and self.copy is not None and len(ids) >= max_copy:
                length, _, recited = self.suffix().propose(np.array(ids[-max_copy:])[::-1], max_copy)
                recited = np.unique(recited)
                if length and p.sum() > p[recited].sum():
                    p[recited] = 0.0
            if temperature <= 0:
                nxt = int(p.argmax())
            else:
                p = p ** (1.0 / temperature)
                order = np.argsort(-p)
                keep = order[: int(np.searchsorted(np.cumsum(p[order]) / p.sum(), top_p)) + 1]
                nxt = int(rng.choice(keep, p=p[keep] / p[keep].sum()))
            ids.append(nxt)
            if no_repeat and len(ids) - start >= no_repeat:
                seen.setdefault(tuple(ids[-no_repeat:-1]), set()).add(nxt)
        return self.decode(ids[start:])

    # ---------------------------------------------------------------- pixels
    def cells(self):
        """The printed 32x32 cell of every character in the vocabulary."""
        if self._cells is None:
            from PIL import Image, ImageDraw, ImageFont

            font = ImageFont.truetype(FONT, 28, index=FONT_INDEX)
            out = np.zeros((len(self.vocab), CELL, CELL), np.uint8)
            for i, c in enumerate(self.vocab):
                if c in (OTHER, "\n", " ") or len(c) != 1:
                    continue
                im = Image.new("L", (CELL, CELL), 0)
                d = ImageDraw.Draw(im)
                l, t, r, b = d.textbbox((0, 0), c, font=font)
                d.text(((CELL - (r - l)) / 2 - l, (CELL - (b - t)) / 2 - t), c, font=font, fill=255)
                out[i] = np.asarray(im)
            self._cells = out
        return self._cells

    def page(self, text, path, cols=32):
        """Write `text` as a page image: a grid of 32x32 cells, ink dark on white."""
        from PIL import Image

        ids = self.encode(text.replace("\n", " "))
        rows = int(np.ceil(len(ids) / cols))
        sheet = np.zeros((rows * CELL, cols * CELL), np.uint8)
        cells = self.cells()
        for k, i in enumerate(ids):
            r, c = divmod(k, cols)
            sheet[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL] = cells[i]
        Image.fromarray(255 - sheet).save(path)
        return sheet.shape

    def eye(self):
        """The reading eye and its description of every character's printed cell."""
        if self._eye is None:
            from ilm.eye import Eye

            eye = Eye(pose_weight=1.0)  # the design E40 confirmed: shape in ink coordinates, and where the ink sits
            self._eye = (eye, eye.look(self.cells()))
        return self._eye

    def _with_examples(self, known, memory):
        """The printed prototypes followed by the stored examples, and the sign of each."""
        import torch

        z = np.load(Path(memory) / "memory.npz")
        idx = np.array([self.index.get(chr(int(c)), -1) for c in z["codepoint"]])
        keep = idx >= 0
        extra = torch.from_numpy(np.concatenate([z["shape"][keep], z["pose"][keep]], 1).astype(np.float32))
        return torch.cat([known, extra]), np.concatenate([np.arange(len(self.vocab)), idx[keep]])

    def _log_base_rate(self):
        """log P(character) with the same floor the predictions have, so that the
        ratio p(c | context) / P(c) never rewards a character for being unknown."""
        n = len(self.vocab)
        if self.text is not None:
            counts = np.bincount(self.text, minlength=n).astype(np.float64)
            return np.log((counts + 1) / (counts.sum() + n))
        uni = np.maximum(self.mem.unigram[2 : 2 + n].astype(np.float64), 0)
        return np.log((1 - self.base.eps) * uni / uni.sum() + self.base.eps / n)

    def _settle(self, seen, x, cand, sim, ids, weight, rounds):
        """Getting used to the page (E42, E45). Identical cells are one form. A pass
        over the page as read gives the reader's probability of every character at
        every cell and, from those, its own average for each character on this page.
        A form's evidence for a candidate is its shape and that average once, and at
        every occurrence log p(candidate | context) - log(average): how much more
        probable the candidate is there than anywhere on the page. Each form takes
        its best candidate and the page is read again."""
        _, form = np.unique(seen.reshape(len(seen), -1), axis=0, return_inverse=True)
        form = form.reshape(-1)
        inked = np.flatnonzero(x.max(1) >= 32)
        if not len(inked):
            return list(ids)
        first = {}
        for t in inked:
            first.setdefault(int(form[t]), int(t))
        cur = list(ids)
        for _ in range(rounds):
            rate, logs = np.zeros(len(self.vocab)), {}
            for t in inked:
                p = self.next_distribution(cur[:t])
                rate += p
                logs[int(t)] = np.log(np.maximum(p[cand[first[int(form[t])]]], 1e-30))
            log_rate = np.log(np.maximum(rate / len(inked), 1e-30))
            acc = {f: weight * sim[t0].astype(np.float64) + log_rate[cand[t0]] for f, t0 in first.items()}
            for t in inked:
                f = int(form[t])
                acc[f] = acc[f] + logs[int(t)] - log_rate[cand[first[f]]]
            choice = {f: int(cand[t0, int(acc[f].argmax())]) for f, t0 in first.items()}
            nxt = list(cur)
            for t in inked:
                nxt[t] = choice[int(form[t])]
            if nxt == cur:
                break
            cur = nxt
        return cur

    def _decide(self, shape, inst, ids, rounds, both_ways=False):
        """Getting used to the page (E49, `ilm.settle`): every distinct picture on
        the page is given the sign the whole page supports, from the text on both
        sides of each occurrence, each distinct context once, any sign allowed, no
        two forms the same sign; a round is kept only if the page as read becomes
        more probable. shape: (forms, signs) shape scores; inst: the form in each cell."""
        from ilm import settle

        n, eps = len(self.vocab), self.par["eps"]
        shown = np.flatnonzero(inst >= 0)

        def left(hist):
            for a in range(0, len(shown), 128):
                pos = shown[a : a + 128]
                yield pos, np.stack([self.next_distribution([int(v) for v in hist[:t]]) for t in pos]).astype(np.float32)

        right = lambda hist, t, C: settle.right_log_probs(self.mem, eps, n, hist, t, C)
        joint = settle.joint_score(self.mem, eps, n, inst, shape)
        if both_ways:  # E52: also work the page out from what is certain, and keep the more probable reading
            out, done = settle.work_out(np.asarray(ids, np.int64), inst, left, settle.kn_left(self.mem, eps, n, inst), n, shape, right, joint, rounds=rounds)
        else:
            out, done = settle.settle(np.asarray(ids, np.int64), inst, left, n, shape, right, joint, rounds=rounds)
        return [int(v) for v in out], done

    def read_lines(self, path, photo=False):
        """Read a page image of printed lines, at any size, with no cells given
        (`ilm.lines`; experiments E53 to E55, tested on Latin print drawn clean and
        level). The reader finds the lines, their frame and the size of the letters,
        cuts each line into pieces and reads it, lets the page decide what its pieces
        are, and reads once more with the page's own letters as examples. Returns the
        text, one line per line of the page.
        photo: the image is a photograph of the page (E56): its light, grain and tilt
        are measured from the page and undone, strokes are made solid, and specks may
        be passed over. Dark print on a lighter ground is assumed."""
        from PIL import Image, ImageFont

        from ilm import lines

        gray = np.asarray(Image.open(path).convert("L"))
        ink = 255 - gray
        eye, _ = self.eye()
        own = ImageFont.truetype(FONT, 28, index=FONT_INDEX)
        n = len(self.vocab)
        protos = lines.prototype_cells(self.vocab, own)
        known = eye.look(protos)
        printed = protos.reshape(n, -1).max(1) > 0
        uni = np.maximum(self.mem.unigram[2 : 2 + n].astype(np.float64), 0) * printed
        ink_mean = float((protos.reshape(n, -1).sum(1) / 255.0 * uni).sum() / uni.sum())
        if self.text is not None:  # lines of the reader's own print, for its slant and letter height
            sample = self.decode(self.text[: 64 * 60]).replace("\n", " ")
        else:
            order = np.argsort(-uni)[:40]
            sample = " ".join("".join(self.vocab[i] for i in np.random.default_rng(0).permutation(order)[:6]) for _ in range(400))
        own_lines = [t for t in (" ".join(sample[i : i + 64].split()) for i in range(0, len(sample), 64)) if t.strip()]
        reference = lines.line_slant([lines.render_line(t, own) for t in own_lines])
        own_height = float(np.median([lines.own_letter_height(own, t) for t in own_lines]))
        dirt = 0.04 if photo else 0.0
        if photo:
            sense = lines.sense_of_first_lines(eye, known, self.mem, self.par["eps"], n, self.index.get(" ", 0), 4 / 0.07, ink_mean, dirt=dirt)
            images = lines.photograph_to_lines(gray, own_height, eye, known, sense)
        else:
            images = lines.page_to_lines(ink, own_height, eye, known)
        if not images:
            return ""
        _, after = lines.read_lines(images, eye, known, self.mem, self.par["eps"], n, self.index.get(" ", 0), 4 / 0.07, ink_mean, printed, reference=reference,
                                    sense_for_gaps="mixture", always=True, depth=0.8, max_atoms=6, dirt=dirt)
        return "\n".join("".join(self.vocab[x] for x in line) for line in after)

    def reference_slant(self):
        """The slant of the reader's own printed cells, each weighted by how often its character occurs."""
        if getattr(self, "_reference_slant", None) is None:
            from ilm.eye import slant, slant_moments

            cells = self.cells()
            w = np.maximum(self.mem.unigram[2 : 2 + len(self.vocab)].astype(np.float64), 0) * (cells.reshape(len(cells), -1).max(1) > 0)
            self._reference_slant = slant(slant_moments(cells), w)
        return self._reference_slant

    def read_page(self, path, cols=None, layer="eye", beta=4.0, context=True, rounds=3, memory=None, rule="page", slant=True):
        """Read a page image cell by cell, in any typeface. Empty cells are spaces.

        layer="eye" (the default): each cell is described by the reading eye
        (`ilm.eye.Eye`: ink coordinates, stroke directions, pooling; no trained
        weight) and compared with the description of every character's printed
        cell. The 16 nearest characters are the candidates, and the reader picks,
        left to right, the one with the largest
        beta * similarity / tau + log p(character | what it has read so far).
        layer=None: each cell is read as the printed character whose pixels are
        nearest. layer=a `FormLayer` or a path to one: a trained layer proposes
        the candidates (experiments E30, E33).
        rounds: after the first reading the reader gets used to the page. Cells
        with the same picture are one form and are given one sign. rule="page"
        (E49, with the eye): the sign the whole page supports, any sign allowed
        (`_decide`). rule="both" (E52; not the default): the page is also worked
        out from what is certain, the surest forms first, and the more probable of
        the two readings is kept; use it when the eye can read little of the page.
        rule="e45": the best of the eye's candidates by what stands before each
        occurrence (`_settle`). 0 rounds turns it off.
        slant: the page's slant is measured from its ink and taken out inside the
        eye's frame (E50; not with stored examples, whose slant is their writers').
        memory: a directory of stored examples for the eye (`scripts/build_eye_memory.py`):
        mean descriptions of signs in handwriting and old scripts, so that those are read too."""
        from PIL import Image

        ink = 255 - np.asarray(Image.open(path).convert("L"), np.float32)
        rows, cols = ink.shape[0] // CELL, cols or ink.shape[1] // CELL
        x = ink[: rows * CELL, : cols * CELL].reshape(rows, CELL, cols, CELL).transpose(0, 2, 1, 3).reshape(-1, CELL * CELL)
        if layer is not None:
            from ilm.form_layer import TAU, FormLayer

            seen = np.clip(x, 0, 255).astype(np.uint8).reshape(-1, CELL, CELL)
            if isinstance(layer, str) and layer == "eye":
                from ilm.eye import nearest

                from ilm.eye import by_sign, page_slant

                eye, known = self.eye()
                labels = None
                if memory is not None:
                    known, labels = self._with_examples(known, memory)
                looked = eye.look(seen, page_slant(seen, self.reference_slant()) if slant and memory is None else 0.0)
                cand, sim = nearest(looked, known, labels=labels, match=eye.match)
            else:
                if not isinstance(layer, FormLayer):
                    layer = FormLayer(layer, self.cells())
                cand, sim = layer.candidates(seen)
            space, ids, out = self.index.get(" ", 0), [], []
            for t in range(len(x)):
                if x[t].max() < 32:  # an empty cell
                    ids.append(space)
                    out.append(" ")
                    continue
                score = (beta / TAU) * sim[t].astype(np.float64)
                if context:
                    score = score + np.log(np.maximum(self.next_distribution(ids)[cand[t]], 1e-30))
                ids.append(int(cand[t, int(score.argmax())]))
                out.append(self.vocab[ids[-1]])
            if context and rounds and rule in ("page", "both") and isinstance(layer, str) and layer == "eye":
                inked = np.flatnonzero(x.max(1) >= 32)
                if len(inked):
                    _, rep, form = np.unique(seen[inked].reshape(len(inked), -1), axis=0, return_index=True, return_inverse=True)
                    inst = -np.ones(len(x), np.int64)
                    inst[inked] = form.reshape(-1)
                    shape = (beta / TAU) * by_sign(looked[inked[rep]], known, len(self.vocab), labels=labels, match=eye.match)
                    cells = self.cells()
                    shape[:, cells.reshape(len(cells), -1).max(1) == 0] = -1e4  # a sign with no printed form cannot be the reading of an inked cell (E50)
                    ids, _ = self._decide(shape, inst, ids, rounds, both_ways=rule == "both")
                out = [" " if x[t].max() < 32 else self.vocab[i] for t, i in enumerate(ids)]
            elif context and rounds:
                ids = self._settle(seen, x, cand, sim, ids, beta / TAU, rounds)
                out = [" " if x[t].max() < 32 else self.vocab[i] for t, i in enumerate(ids)]
            return "".join(out).rstrip()
        g = self.cells().reshape(len(self.vocab), -1).astype(np.float32)
        gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        out = []
        for a in range(0, len(x), 256):
            xb = x[a : a + 256]
            norm = np.linalg.norm(xb, axis=1, keepdims=True)
            best = ((xb / np.maximum(norm, 1e-6)) @ gn.T).argmax(1)
            out += [self.vocab[b] if n > 1e-3 else " " for b, n in zip(best, norm[:, 0])]
        return "".join(out).rstrip()


def vocabulary(text, limit=None):
    chars, counts = np.unique(list(text), return_counts=True)
    order = np.argsort(-counts, kind="stable")
    keep = [str(chars[i]) for i in order[: limit - 1 if limit else None]]
    return [OTHER] + keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--text"), b.add_argument("--stream"), b.add_argument("--omega"), b.add_argument("--dev")
    b.add_argument("--chars", type=int), b.add_argument("--vocab", type=int), b.add_argument("--prune", action="store_true")
    b.add_argument("--copy", action="store_true", help="keep the training text and copy from it (E31)")
    b.add_argument("--page-image", action="store_true", help="tilt the counts by an image of what the page is about (E34)")
    b.add_argument("--out", required=True)
    for name in ("score", "write", "read"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        if name == "score":
            p.add_argument("--text", required=True)
        else:
            p.add_argument("--chars", type=int, default=120), p.add_argument("--temperature", type=float, default=0.8)
            p.add_argument("--top-p", type=float, default=0.9), p.add_argument("--seed", type=int, default=0), p.add_argument("--png")
            p.add_argument("--max-copy", type=int, default=12, help="longest run that may be taken from the training text (0: no limit)")
            if name == "read":
                p.add_argument("--layer", default="eye", help='"eye" (default; nothing trained), "pixels" (nearest printed character), or a directory with a trained layer')
                p.add_argument("--beta", type=float, default=4.0, help="weight of shape against context")
                p.add_argument("--memory", help="stored examples for the eye (a directory with memory.npz): handwriting and old scripts")
                p.add_argument("--rule", default="page", choices=("page", "both", "e45"), help="how the reader gets used to the page: the page decides (E49, E50); both ways, for pages the eye can hardly read (E52); or the rule of E45")
                p.add_argument("--rounds", type=int, default=3, help="rounds of getting used to the page (0: first reading only)")
                p.add_argument("--cols", type=int, help="cells per row (default: the image width over 32)")
                p.add_argument("--lines", action="store_true", help="the image is a page of printed lines at any size, not cut into cells (E53 to E55; Latin print)")
                p.add_argument("--photo", action="store_true", help="with --lines: the image is a photograph of the page; its light, grain and tilt are measured and undone (E56)")
            p.add_argument("--prompt" if name == "write" else "--image", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        if a.text:
            text = Path(a.text).read_text(encoding="utf-8")
            vocab = vocabulary(text, a.vocab)
            index = {c: i for i, c in enumerate(vocab)}
            ids = np.array([index.get(c, 0) for c in text], np.int64)
            cut = max(len(ids) - min(2 ** 18, len(ids) // 10), 65)
            ids, dev = ids[:cut], ids[cut:]  # the last tenth (at most 2^18 characters) fits the seven weights
        else:
            vocab = json.loads(Path(a.omega).read_text(encoding="utf-8"))["omega"]
            ids, dev = np.load(a.stream, mmap_mode="r"), np.load(a.dev)
        if a.chars:
            ids = ids[: a.chars]
        r = Reader.build(ids, vocab, dev, prune=a.prune, copy=a.copy, page=a.page_image)
        r.save(a.out)
        print(json.dumps(r.info))
        return
    r = Reader.load(a.model)
    if a.cmd == "score":
        print(json.dumps(r.score(Path(a.text).read_text(encoding="utf-8"))))
        return
    if a.cmd == "read" and a.lines:
        print(r.read_lines(a.image, photo=a.photo))
        return
    prompt = a.prompt if a.cmd == "write" else r.read_page(a.image, cols=a.cols, layer=None if a.layer == "pixels" else a.layer, beta=a.beta, memory=a.memory, rule=a.rule, rounds=a.rounds)
    out = r.write(prompt, a.chars, a.temperature, a.top_p, a.seed, max_copy=a.max_copy)
    if a.cmd == "read":
        print("read:   ", prompt)
    print("written:", out)
    if a.png:
        r.page(out, a.png)


if __name__ == "__main__":
    main()
