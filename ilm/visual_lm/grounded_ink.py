"""A source-conditioned word and glyph writer for aligned image streams."""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm.ink_spelling import cells
from ilm.visual_lm.natural_reason import (
    ReasonWriter,
    picture,
    read_runs,
    row_picture,
    shape,
)

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "models/paired_reason_revision"
MODEL = ROOT / "models/grounded_ink_writer"
# Control addresses do not denote ink. The word bank's zero address is STOP.
BEGIN, BREAK, PAD = -1, -2, -3
NEVER = -1e30


@lru_cache(maxsize=1)
def atlas():
    with ZipFile(PARENT / "atlas.zip") as stream:
        return tuple(stream.read(name) for name in sorted(stream.namelist()))


def pad(rows, fill):
    width = max(map(len, rows))
    return torch.tensor([list(row) + [fill] * (width - len(row)) for row in rows])


class GroundedInkWriter(ReasonWriter):
    def __init__(self, words):
        super().__init__(len(words) + 1)
        self.bank = words
        self.address = {w: i for i, w in enumerate(words, 1)}
        if len(self.address) != len(words):
            raise ValueError("The frozen word atlas must contain unique bitmaps")
        self.palette = tuple(dict.fromkeys(g for w in words for g in cells(w)))
        self.glyph_address = {g: i for i, g in enumerate(self.palette, 1)}
        self.layout = nn.Parameter(torch.zeros(64))
        self.route = nn.Linear(128, 3)  # inherited routes, spell a word, sentence break
        self.glyph_initial = nn.Linear(128, 48)
        self.glyph_embedding = nn.Embedding(1 + len(self.palette), 32)
        self.speller = nn.GRU(32, 48, batch_first=True)
        self.glyph_readout = nn.Linear(48, 1 + len(self.palette))

    @lru_cache(maxsize=8192)
    def glyph_ids(self, word):
        return tuple(self.glyph_address.get(g, -1) for g in cells(word))

    def heads(self, encoded, history_eye, history_ids, src_ids, hidden=None):
        enc, keys, prior, mask, initial = encoded
        x = torch.tanh(self.eye(history_eye))
        x = torch.where(history_ids.eq(BEGIN).unsqueeze(-1), self.start, x)
        x = torch.where(history_ids.eq(BREAK).unsqueeze(-1), self.layout, x)
        dec, state = self.decoder(x, initial if hidden is None else hidden)
        matching = history_ids.unsqueeze(-1).eq(src_ids[:, None])
        continuation = F.pad(matching[:, :, :-1], (1, 0))
        scores = dec @ keys.transpose(1, 2) / keys.size(-1) ** 0.5 + prior
        scores = scores + self.continue_copy * continuation
        att = scores.masked_fill(~mask[:, None], NEVER).log_softmax(-1)
        context = torch.cat((dec, att.exp() @ enc), -1)
        copy = self.copy(context)
        route = self.route(context).log_softmax(-1)
        base = route[..., 0:1]
        bank = self.words(context).log_softmax(-1) + base + F.logsigmoid(-copy)
        pointer = att + base + F.logsigmoid(copy)
        return bank, pointer, route, att, context, state

    def spelling(self, contexts, sequences):
        """Normalized likelihood of each specified nonempty word, including its end."""
        if any(not s or min(s) < 1 for s in sequences):
            raise ValueError("Spelling requires a reachable nonempty glyph sequence")
        previous = pad([[0, *s] for s in sequences], 0)
        desired = pad([[*s, 0] for s in sequences], -1)
        initial = torch.tanh(self.glyph_initial(contexts)).unsqueeze(0)
        hidden, _ = self.speller(self.glyph_embedding(previous), initial)
        logits = self.glyph_readout(hidden)
        first = logits[:, 0, :].clone()
        first[:, 0] = NEVER  # no empty word
        logits = torch.cat((first[:, None], logits[:, 1:, :]), dim=1)
        logp = (
            logits.log_softmax(-1)
            .gather(-1, desired.clamp_min(0).unsqueeze(-1))
            .squeeze(-1)
        )
        return (logp * desired.ge(0)).sum(-1)

    def loss(self, batch, witness_weight=0.0):
        """Teacher-force emitted ink; sum probabilities of indistinguishable motor paths."""
        if not batch:
            raise ValueError("Empty training batch")
        index = {}

        def external(word):
            if word in self.address:
                return self.address[word]
            return index.setdefault(word, len(self.bank) + 1 + len(index))

        src, targets, target_words, annotations = [], [], [], []
        for b in batch:
            if (
                not b["src"]
                or len(b["src"]) != len(b["regions"])
                or not all(b["groups"])
            ):
                raise ValueError("Incomplete source, region mask or answer")
            src.append([external(w) for w in b["src"]])
            ids, words, evidence = [], [], []
            for k, group in enumerate(b["groups"]):
                if k:
                    ids.append(BREAK)
                    words.append(None)
                    evidence.append(None)
                words.extend(group)
                ids.extend(external(w) for w in group)
                witness = b["witnesses"][k] if b["witnesses"] is not None else None
                if witness is not None and (
                    len(witness) != len(b["src"]) or not any(witness)
                ):
                    raise ValueError("Empty or misaligned source witness")
                evidence.extend([witness] * len(group))
            targets.append(ids + [0])
            target_words.append(words + [None])
            annotations.append(evidence + [None])

        src_ids = pad(src, PAD)
        expected = pad(targets, PAD)
        regions = pad([b["regions"] for b in batch], 0)

        def features(rows, width):
            return torch.from_numpy(
                np.stack(
                    [
                        np.stack(
                            [shape(w or b"") for w in row]
                            + [shape(b"")] * (width - len(row))
                        )
                        for row in rows
                    ]
                )
            )

        encoded = self.encode(
            features([b["src"] for b in batch], src_ids.size(1)), regions
        )
        history = F.pad(expected[:, :-1], (1, 0), value=BEGIN)
        eyes = features([[None, *r[:-1]] for r in target_words], expected.size(1))
        bank, ptr, gate, att, context, _ = self.heads(encoded, eyes, history, src_ids)
        known = expected.ge(0) & expected.le(len(self.bank))
        whole = bank.gather(
            -1, expected.clamp(0, len(self.bank)).unsqueeze(-1)
        ).squeeze(-1)
        base = whole.masked_fill(~known, NEVER)
        same = src_ids[:, None].eq(expected.unsqueeze(-1)) & expected.gt(0).unsqueeze(
            -1
        )
        copy = ptr.masked_fill(~same, NEVER).logsumexp(-1)
        spell = context.new_full(expected.shape, NEVER)
        positions, seqs = [], []
        for i, row in enumerate(target_words):
            for j, w in enumerate(row):
                if w is None:
                    continue
                gs = self.glyph_ids(w)
                if min(gs) > 0:
                    positions.append((i, j))
                    seqs.append(gs)
                elif not known[i, j] and not same[i, j].any():
                    raise ValueError("Target word has no optical emission path")
        if positions:
            i, j = zip(*positions)
            spell[i, j] = self.spelling(context[i, j], seqs) + gate[i, j, 1]
        logp = torch.logsumexp(torch.stack((base, copy, spell)), dim=0)
        logp = torch.where(expected.eq(BREAK), gate[..., 2], logp)
        valid = expected.ne(PAD)
        nll = -logp[valid].mean()
        witnesses = torch.zeros_like(att, dtype=torch.bool)
        for i, row in enumerate(annotations):
            for j, w in enumerate(row):
                if w is not None:
                    witnesses[i, j, : len(w)] = torch.tensor(w)
        annotated = witnesses.any(-1)
        aux = context.new_zeros(())
        if annotated.any():
            aux = -att.masked_fill(~witnesses, NEVER).logsumexp(-1)[annotated].mean()
        return nll + witness_weight * aux, dict(
            nll=float(nll.detach()),
            witness=float(aux.detach()),
            positions=int(valid.sum()),
            annotated=int(annotated.sum()),
        )

    def spell_proposals(self, context, width=3, limit=24):
        """Bounded glyph beam. Keep completed words independently of live prefixes."""
        initial = torch.tanh(self.glyph_initial(context)).reshape(1, 1, -1)
        paths, values, previous, state = (
            [()],
            torch.zeros(1),
            torch.zeros(1, dtype=torch.long),
            initial,
        )
        finished = []
        for depth in range(limit + 1):
            y, state = self.speller(self.glyph_embedding(previous[:, None]), state)
            logits = self.glyph_readout(y[:, 0])
            if not depth:
                logits[:, 0] = NEVER
            scores = logits.log_softmax(-1) + values[:, None]
            if depth:
                finished.extend((float(v), p) for v, p in zip(scores[:, 0], paths))
            ranked = scores[:, 1:].flatten()
            values, addresses = ranked.topk(min(width, len(ranked)))
            if finished and max(v for v, _ in finished) >= float(values[0]):
                break
            if depth == limit:
                break
            parents = addresses // len(self.palette)
            previous = addresses % len(self.palette) + 1
            paths = [paths[u] + (int(v),) for u, v in zip(parents, previous)]
            state = state[:, parents].contiguous()
        return [
            b"".join(self.palette[g - 1] for g in path)
            for _, path in sorted(finished, reverse=True)[:width]
        ], depth == limit

    @torch.inference_mode()
    def answer(self, page, question, limit=72):
        rows = read_runs(page)
        qs = sum(read_runs(question), [])
        head, body = rows[0], sum(rows[1:], [])
        if not head or not body or not qs or limit < 1:
            raise ValueError(
                "Supply a headword, dictionary passage and question in aligned cells"
            )
        src = head + body + qs
        region = torch.tensor([[1] * len(head) + [2] * len(body) + [3] * len(qs)])
        unknown = dict.fromkeys(w for w in src if w not in self.address)
        extra = {w: i + len(self.bank) + 1 for i, w in enumerate(unknown)}
        extra_words = {i: w for w, i in extra.items()}
        ids = dict(self.address)
        ids.update(extra)
        src_ids = torch.tensor([[ids[w] for w in src]])
        enc = self.encode(
            torch.from_numpy(np.stack([shape(w) for w in src]))[None], region
        )
        prev, ink, state = BEGIN, b"", None
        groups, trace, spell_caps = [[]], [], 0
        for step in range(limit):
            b, p, gate, _, ctx, state = self.heads(
                enc,
                torch.from_numpy(shape(ink))[None, None],
                torch.tensor([[prev]]),
                src_ids,
                state,
            )
            # Pool duplicate word surfaces before comparing with spelling and layout.
            weights = F.pad(
                b[0, 0].exp(), (0, max(src_ids.max().item() - len(self.bank), 0))
            )
            weights.scatter_add_(0, src_ids[0], p[0, 0].exp())

            def word(i):
                return self.bank[i - 1] if i <= len(self.bank) else extra_words[i]

            best_ids = torch.topk(
                weights[1:], min(8, len(weights) - 1)
            ).indices.tolist()
            candidates = [word(i + 1) for i in best_ids]
            proposed, cap = self.spell_proposals(ctx[0, 0])
            spell_caps += int(cap)
            candidates = list(dict.fromkeys(candidates + proposed))
            scores = [
                float(weights[ids[w]]) if w in ids and ids[w] < len(weights) else 0.0
                for w in candidates
            ]
            valid = [
                (i, self.glyph_ids(w))
                for i, w in enumerate(candidates)
                if min(self.glyph_ids(w)) > 0
            ]
            if valid:
                probs = (
                    self.spelling(
                        ctx[0, 0].expand(len(valid), -1), [s for _, s in valid]
                    )
                    + gate[0, 0, 1]
                ).exp()
                for (i, _), v in zip(valid, probs):
                    scores[i] += float(v)
            choices = [float(weights[0]), float(gate[0, 0, 2].exp()), *scores]
            action = int(np.argmax(choices))
            if action == 0:
                trace.append("stop")
                break
            if action == 1:
                groups.append([])
                trace.append("break")
                prev, ink = BREAK, b""
            else:
                ink = candidates[action - 2]
                prev = (
                    ids.setdefault(ink, max(ids.values()) + 1)
                    if ink not in ids
                    else ids[ink]
                )
                groups[-1].append(ink)
                trace.append(
                    "source"
                    if ink in src
                    else "bank"
                    if ink in self.address
                    else "spelled"
                )
        return groups, dict(
            stopped=trace[-1] == "stop",
            steps=len(trace),
            trace=trace,
            spelling_depth_caps=spell_caps,
            empty_groups=sum(not g for g in groups),
        )


def render_answer(groups):
    """Render all emitted breaks, including leading, repeated or trailing breaks."""
    rows = []
    for i, group in enumerate(groups):
        if i:
            rows.append([])
        if group:
            rows.extend(read_runs(picture(group)))
    return row_picture(rows or [[]])


def build_writer():
    model = GroundedInkWriter(atlas())
    missing, extra = model.load_state_dict(
        load_file(PARENT / "ordinary.safetensors"), strict=False
    )
    if extra or any(
        not k.startswith(("route.", "layout", "glyph_", "speller.")) for k in missing
    ):
        raise ValueError("The parent checkpoint and optical writer disagree")
    return model


def load_writer(arm):
    if arm not in ("ordinary", "witnessed"):
        raise ValueError("Unknown grounded ink writer arm")
    model = GroundedInkWriter(atlas())
    model.load_state_dict(load_file(MODEL / f"{arm}.safetensors"))
    return model.eval()
