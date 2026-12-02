"""DiscoFuse word-image writer. Corpus IDs address ink; they have no learned embeddings."""

import torch
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm.discourse_actions import BEGIN, BREAK, OPS, PAD, STOP
from ilm.visual_lm.natural_reason import FEATURES, ReasonWriter


class DiscourseWriter(ReasonWriter):
    """Write a word, BREAK, or STOP at each step, using only pictured body words.

    A word first selects a bank or source address, then one of eight operations.
    All address/operation paths producing the same surface denote one event.
    The bank contains ink only. Its address zero is an ordinary word.
    """

    def __init__(self, bank_size=3428, hidden=64):
        if bank_size < 1:
            raise ValueError("The word bank must contain ink")
        super().__init__(bank_size, hidden)
        self.after_break = nn.Parameter(torch.zeros(hidden))
        self.action = nn.Linear(2 * hidden, 3)  # word, break, stop
        self.operation = nn.Linear(2 * hidden, OPS)

    def _source(self, src, features):
        if (
            src.ndim != 2
            or not src.shape[1]
            or features.shape != (*src.shape, FEATURES)
        ):
            raise ValueError(
                "Expected [B,S] source addresses and [B,S,200] optical features"
            )
        visible = src.ge(0)
        torch._assert_async(
            visible.any(dim=1).all(), "Every example requires source ink"
        )
        return self.encode(features.to(self.eye.weight.dtype), 2 * visible.long())

    def _heads(self, source, src, features, history, state=None):
        enc, keys, prior, mask, initial = source
        x = torch.tanh(self.eye(features.to(self.eye.weight.dtype)))
        x = torch.where(history.eq(BEGIN).unsqueeze(-1), self.start, x)
        x = torch.where(history.eq(BREAK).unsqueeze(-1), self.after_break, x)
        dec, state = self.decoder(x, initial if state is None else state)

        same = history[:, :, None].eq(src[:, None, :]) & mask[:, None, :]
        continuation = F.pad(same[:, :, :-1], (1, 0))
        scores = dec @ keys.transpose(1, 2) / keys.size(-1) ** 0.5
        scores = scores + prior + self.continue_copy * continuation
        attention = (
            scores.float().masked_fill(~mask[:, None], -torch.inf).log_softmax(-1)
        )
        context = torch.cat((dec, attention.exp().to(enc.dtype) @ enc), -1)
        action = self.action(context).float().log_softmax(-1)
        copy = self.copy(context).float()
        word = action[..., :1]
        bank = self.words(context).float().log_softmax(-1) + word + F.logsigmoid(-copy)
        pointer = attention + word + F.logsigmoid(copy)
        ops = self.operation(context).float().log_softmax(-1)
        return bank, pointer, ops, action, state

    def token_logp(self, batch):
        """Teacher-forced conditional log masses [B,T]. PAD contributes zero.

        discourse_actions.batch_for supplies sparse [N,4] (example,time,address,op) tensors,
        with each distinct matching path exactly once. A word without a route
        has log probability -inf. All reductions and log normalizers use FP32.
        """
        src, targets, history = batch["src"], batch["targets"], batch["history_ids"]
        features = batch["history_features"]
        if (
            targets.ndim != 2
            or history.shape != targets.shape
            or features.shape != (*targets.shape, FEATURES)
        ):
            raise ValueError("Misaligned targets, history IDs or optical history")
        source = self._source(src, batch["src_features"])
        bank, pointer, ops, action, _ = self._heads(source, src, features, history)
        sites, paths = [], []
        for addresses, key in ((bank, "bank_match"), (pointer, "src_match")):
            matches = batch[key]
            if matches.ndim != 2 or matches.size(1) != 4:
                raise ValueError(f"{key} must have shape [N,4]")
            b, t, anchor, op = matches.unbind(1)
            sites.append(b * targets.size(1) + t)
            paths.append(addresses[b, t, anchor] + ops[b, t, op])
        site, logp = torch.cat(sites), torch.cat(paths)
        # Segment logsumexp needs storage only for matching aliases, never [B,T,K,8].
        peaks = logp.new_full((targets.numel(),), -torch.inf)
        peaks.scatter_reduce_(0, site, logp.detach(), reduce="amax")
        shifts = peaks.masked_fill(peaks.isneginf(), 0)
        totals = torch.zeros_like(peaks).scatter_add_(
            0, site, (logp - shifts[site]).exp()
        )
        absent = totals.eq(0)
        words = (shifts + totals.masked_fill(absent, 1).log()).masked_fill(
            absent, -torch.inf
        )
        result = torch.where(targets.eq(BREAK), action[..., 1], words.view_as(targets))
        result = torch.where(targets.eq(STOP), action[..., 2], result)
        return result.masked_fill(targets.eq(PAD), 0)

    def sequence_logp(self, batch):
        """Complete-sequence log likelihood in nats [B], including every BREAK and STOP."""
        return self.token_logp(batch).sum(1)

    def loss(self, batch):
        """Mean negative complete-sequence log likelihood across the supplied views."""
        return -self.sequence_logp(batch).mean()

    def forward(self, batch):
        return self.loss(batch)

    @torch.inference_mode()
    def generate(self, src_ids, source_features, index, max_steps=100):
        """Return (groups, metadata) for one unpadded pictured body.

        index.bank_ids gives bank addresses in training order. index.emit(id, op)
        resolves every motor path; index.features_for([id]) returns feedback for
        emitted ink. BREAK preserves empty groups. Ties prefer STOP, BREAK, then
        the first matching surface in bank/source address and operation order.
        """
        device = self.start.device
        src = torch.as_tensor(src_ids, dtype=torch.long, device=device)
        if src.ndim != 1 or not src.numel() or max_steps < 1:
            raise ValueError("Supply a nonempty source and a positive decoding limit")
        word_ids = src.tolist()
        if min(word_ids) < 0 or len(index.bank_ids) != self.words.out_features:
            raise ValueError("Expected unpadded source words and the fitted bank size")
        src = src[None]
        eye = torch.as_tensor(
            source_features, dtype=self.eye.weight.dtype, device=device
        )
        source = self._source(src, eye[None])
        # Dense only over reachable surfaces on THIS page; corpus addresses may be sparse.
        destinations = [
            index.emit(w, op) for w in [*index.bank_ids, *word_ids] for op in range(OPS)
        ]
        if min(destinations) < 0:
            raise ValueError(
                "Motor operations must return a nonnegative surface address"
            )
        surface = list(dict.fromkeys(destinations))
        group = {w: i for i, w in enumerate(surface)}
        aliases = torch.tensor(
            [group[w] for w in destinations], dtype=torch.long, device=device
        )

        groups, trace, conditional = [[]], [], []
        controls = self.start.new_zeros(1, 1, FEATURES)
        previous, feedback, state = BEGIN, controls, None
        for _ in range(max_steps):
            history = src.new_full((1, 1), previous)
            bank, pointer, ops, action, state = self._heads(
                source, src, feedback, history, state
            )
            anchors = torch.cat((bank[0, 0], pointer[0, 0]))
            # Double precision accumulation limits rounding across repeated addresses.
            route_mass = (anchors[:, None].double() + ops[0, 0].double()).exp()
            mass = route_mass.new_zeros(len(surface)).scatter_add_(
                0, aliases, route_mass.flatten()
            )
            choices = torch.cat((action[0, 0, [2, 1]].double().exp(), mass))
            pick = int(choices.argmax())
            conditional.append(choices[pick].log())
            previous = (STOP, BREAK)[pick] if pick < 2 else surface[pick - 2]
            trace.append(previous)
            if previous == STOP:
                break
            if previous == BREAK:
                groups.append([])
                feedback = controls
            else:
                groups[-1].append(previous)
                feedback = torch.as_tensor(
                    index.features_for([previous]), device=device, dtype=eye.dtype
                ).reshape(1, 1, FEATURES)
        return groups, dict(
            stopped=trace[-1] == STOP,
            steps=len(trace),
            trace=trace,
            logp=torch.stack(conditional).tolist(),
        )
