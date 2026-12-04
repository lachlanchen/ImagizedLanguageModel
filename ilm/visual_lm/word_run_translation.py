"""Chinese-conditioned masked translation on whole native English word images."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from ilm.visual_lm import usage_writer as glyph
from ilm.visual_lm.translation_writer import CONFIG, LIMIT
from scripts.write_visual_usage import open_png, png

WHITE = sha256(bytes(1024)).hexdigest()
ESCAPE = 1 / 1024
FEATURES = 4 * 64 + 128 + 1
DIM = 128


def segment(cells, white):
    """Each item is a complete nonwhite run and its preceding physical gap. EOS is empty."""
    pairs = []
    run = []
    gap = 0
    for cell in cells:
        if cell == white:
            if run:
                pairs.append((tuple(run), gap))
                run = []
                gap = 0
            gap += 1
        else:
            run.append(cell)
    if run:
        pairs.append((tuple(run), gap))
        gap = 0
    pairs.append(((), gap))
    return pairs


def features(inv, runs):
    keys = [bytes.fromhex(glyph.key(b)) for b in inv.blobs]
    optical = np.frombuffer(b"".join(inv.blobs), np.uint8).reshape(-1, 8, 4, 8, 4)
    optical = optical.mean((2, 4), dtype=np.float32).reshape(-1, 64) / 255.0
    result = np.zeros((len(runs), FEATURES), np.float32)
    for i, word in enumerate(runs[1:], 1):
        ix = np.asarray(word) - glyph.OFFSET
        images = optical[ix]
        weights = np.arange(1, len(ix) + 1, dtype=np.float32)
        weights /= weights.sum()
        result[i, :256] = np.concatenate(
            (images[0], images[-1], weights[::-1] @ images, weights @ images)
        )
        for a, b in zip(ix, ix[1:]):
            digest = sha256(keys[a] + keys[b]).digest()
            result[i, 256 + digest[0] % 128] += 1 if not digest[1] & 1 else -1
        result[i, 256:-1] /= max(1, len(ix) - 1)
        result[i, -1] = math.log1p(len(ix))
    return torch.from_numpy(result)


def donors(n, assignment):
    indices = list(range(n))
    if assignment == "genuine":
        return indices
    if assignment != "permuted" or n < 3:
        raise ValueError("Invalid spelling feature reassignment")
    cycle = indices[1:]
    random.Random(20261227).shuffle(cycle)
    for i, j in zip(cycle, cycle[1:] + cycle[:1]):
        indices[i] = j
    return indices


def architecture(max_words, max_gap, cfg=CONFIG, assignment="genuine"):
    return dict(
        version=1,
        spelling_assignment=assignment,
        config=asdict(cfg),
        max_words=max_words,
        max_gap=max_gap,
        physical_cap=LIMIT,
        prototype_dimension=DIM,
        spelling_features=FEATURES,
    )


class MaskedWriter(glyph.Writer):
    def __init__(self, inv, runs, max_words, max_gap, cfg=CONFIG, assignment="genuine"):
        super().__init__(inv, cfg)
        del self.out
        self.max_words, self.max_gap = max_words, max_gap
        self.prototype = nn.Parameter(torch.empty(len(runs), DIM))
        nn.init.normal_(self.prototype, std=0.06)
        self.spell = nn.Linear(FEATURES, DIM, bias=False)
        self.register_buffer(
            "spelling",
            features(inv, runs)[donors(len(runs), assignment)],
            persistent=False,
        )
        self.mask = nn.Parameter(torch.zeros(cfg.width))
        self.gap = nn.Embedding(max_gap + 1, cfg.width)
        self.word_in = nn.Linear(DIM, cfg.width)
        self.span = nn.Linear(1, cfg.width)
        self.output_word = nn.Linear(cfg.width, DIM)
        self.word_bias = nn.Parameter(torch.zeros(len(runs)))
        self.output_gap = nn.Linear(cfg.width, max_gap + 1)
        self.length = nn.Linear(cfg.width, max_words + 1)

    def prototypes(self):
        return self.prototype + self.spell(self.spelling)

    def source_state(self, src):
        memory, pad = self.encode(src)
        scale = (~pad).unsqueeze(-1)
        pooled = (memory * scale).sum(1) / scale.sum(1)
        return memory, pad, self.length(pooled)

    def slots(self, state, words, gaps, masked, valid, proto):
        mem, pad, _ = state
        n = words.shape[1]
        pos = torch.arange(n, device=words.device, dtype=torch.float32)
        freq = torch.exp(
            torch.arange(0, self.cfg.width, 2, device=words.device)
            * (-math.log(10000.0) / self.cfg.width)
        )
        angle = pos[:, None] * freq[None, :]
        position = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)
        content = self.word_in(proto[words]) + self.gap(gaps)
        content = torch.where(masked[:, :, None], self.mask, content)
        size = valid.sum(-1, keepdim=True).float().log1p()
        return self.writer(
            content + position + self.span(size)[:, None, :],
            mem,
            tgt_key_padding_mask=~valid,
            memory_key_padding_mask=pad,
        )

    def heads(self, h, proto):
        return F.linear(self.output_word(h), proto, self.word_bias), self.output_gap(h)


def draw(inv, runs, words, gaps):
    indices = []
    white = inv.ids[WHITE]
    for word, count in zip(words, gaps, strict=True):
        upcoming = (white,) * count + runs[word]
        room = LIMIT - len(indices)
        indices.extend(upcoming[:room])
        if len(upcoming) > room:
            stop = "cap"
            break
        if word == 0:
            stop = "eos"
            break
    else:
        stop = "no_eos"
    raw = png(glyph.image_from_ink([inv.blobs[i - glyph.OFFSET] for i in indices]))
    return raw, stop, len(indices)


class WordRunTranslator:
    def __init__(self, model, inv, indices):
        self.model = model.eval()
        self.inv = inv
        self.indices = tuple(tuple(w) for w in indices)
        lookup = {v: k for k, v in inv.ids.items()}
        self.runs = tuple(tuple(lookup[i] for i in w) for w in indices)
        self.word_index = {w: i for i, w in enumerate(self.runs)}
        self.device = model.mask.device
        with torch.no_grad():
            self.proto = model.prototypes().detach()

    @classmethod
    def load(cls, directory, device="cpu"):
        root = Path(directory)
        spec = json.loads((root / "architecture.json").read_bytes())
        cfg = glyph.Config(**spec["config"])
        assignment = spec["spelling_assignment"]
        if spec != architecture(spec["max_words"], spec["max_gap"], cfg, assignment):
            raise ValueError("Invalid masked word writer architecture")
        inv = glyph.Inventory.load(root)
        rows = json.loads((root / "runs.json").read_bytes())
        runs = tuple(tuple(word) for word in rows)
        permitted = set(inv.output) - {inv.ids[WHITE]}
        if (
            not runs
            or runs[0]
            or len(set(runs)) != len(runs)
            or not all(word and all(i in permitted for i in word) for word in runs[1:])
        ):
            raise ValueError("Invalid native prototypes")
        model = MaskedWriter(
            inv, runs, spec["max_words"], spec["max_gap"], cfg, assignment
        )
        model.load_state_dict(load_file(str(root / "writer.safetensors")))
        return cls(model.to(device), inv, runs)

    @torch.inference_mode()
    def condition(self, source_png):
        keys, bank = glyph.read_image(open_png(source_png))
        if not keys or len(keys) > self.model.cfg.max_len:
            raise ValueError("Source outside optical position bank")
        if any(k not in self.inv.ids for k in keys):
            self.inv.add(keys, bank)
            self.model.update_ink(self.inv)
        return self.model.source_state(glyph.pad([self.inv.ids_of(keys)], self.device))

    def empty_canvas(self, n):
        w = torch.zeros((1, n), dtype=torch.long, device=self.device)
        return w, w.clone(), torch.ones_like(w, dtype=torch.bool)

    @torch.inference_mode()
    def generate_conditioned(self, state, passes=4):
        if passes not in (1, 4):
            raise ValueError("Expected 1 or 4 passes")
        length = int(state[2][0].argmax())
        n = length + 1
        words, gaps, active = self.empty_canvas(n)
        valid = active.clone()
        confidence = torch.zeros_like(words, dtype=torch.float32)
        trace = []
        for step in range(1, passes + 1):
            before = active[0].tolist()
            h = self.model.slots(state, words, gaps, active, valid, self.proto)
            # Previously committed cells keep their original identities and scores.
            if active.any():
                wl, gl = self.model.heads(h[active], self.proto)
                ws, w = F.log_softmax(wl.float(), -1).max(-1)
                gs, g = F.log_softmax(gl.float(), -1).max(-1)
                words[active], gaps[active], confidence[active] = w, g, ws + gs
            ranked = sorted(
                (i for i, on in enumerate(before) if on),
                key=lambda i: (-float(confidence[0, i]), i),
            )
            left = 0 if passes == 1 else (4 - step) * n // 4
            commits = ranked[: len(ranked) - left]
            active[0, commits] = False
            trace.append(
                {
                    "pass": step,
                    "active": before,
                    "word_ids": words[0].tolist(),
                    "gaps": gaps[0].tolist(),
                    "confidence": confidence[0].tolist(),
                    "commits": commits,
                }
            )
        word_ids, gap_ids = words[0].tolist(), gaps[0].tolist()
        raw, stop, cells = draw(self.inv, self.indices, word_ids, gap_ids)
        return dict(
            png=raw,
            length=cells,
            stop=stop,
            predicted_words=length,
            passes=passes,
            word_ids=word_ids,
            gaps=gap_ids,
            trace=trace,
        )

    def generate(self, source_png, passes=4):
        return self.generate_conditioned(self.condition(source_png), passes)

    @torch.inference_mode()
    def score_conditioned(self, state, target_png):
        image = open_png(target_png)
        if (
            image.mode == "L"
            and image.size == (1, 32)
            and image.getextrema() == (255, 255)
        ):
            keys = ()
        else:
            keys = glyph.read_image(image)[0]
        pairs = segment(keys, WHITE)
        n = len(pairs)
        words, gaps, mask = self.empty_canvas(n)
        h = self.model.slots(state, words, gaps, mask, mask, self.proto)
        wl, gl = self.model.heads(h[0], self.proto)
        known = math.log1p(-ESCAPE)
        escape = math.log(ESCAPE)
        wp = F.log_softmax(wl.float(), -1)
        gp = F.log_softmax(gl.float(), -1)
        length_known = n - 1 <= self.model.max_words
        total = (
            float(F.log_softmax(state[2][0].float(), -1)[n - 1]) + known
            if length_known
            else escape
        )
        unknown = []
        large = []
        for i, (word, gap) in enumerate(pairs):
            idx = self.word_index.get(word)
            if idx is None:
                unknown.append(i)
                total += escape
            else:
                total += known + float(wp[i, idx])
            if gap > self.model.max_gap:
                large.append(i)
                total += escape
            else:
                total += known + float(gp[i, gap])
        within = len(keys) <= LIMIT
        addressed = not unknown and not large and length_known and within
        denom = 1 + 2 * n
        return dict(
            score=total / denom,
            strict_score=total / denom if addressed else -math.inf,
            log_score=total,
            events=denom,
            words=n - 1,
            unknown_positions=unknown,
            gap_overflow_positions=large,
            length_supported=length_known,
            within_cap=within,
            fully_addressed=addressed,
        )

    def score_target(self, source_png, target_png):
        return self.score_conditioned(self.condition(source_png), target_png)
