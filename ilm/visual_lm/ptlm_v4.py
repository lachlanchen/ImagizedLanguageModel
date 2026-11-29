"""PTLM v4 for E7 (references/ptlm_v4_gate_protocol.md): v3 whose pointer gate
also sees statistics of the two distributions it mixes.

Kept in its own module so that v1-v3 code paths stay byte-for-byte unchanged.
The forward pass is v2/v3's with one difference: the pointer gate's logit adds a
zero-initialised linear term in
  * log q0(H): the base mass on copyable runs,
  * log E_pi[pi / q0]: the self-estimated likelihood ratio of `gate_slope_zero`,
  * 1[an exact induction match exists].
"""

import math

import torch
from torch import nn

from ilm.visual_lm.ptlm import EPS_SPELL, FIRST_TARGET, P_PAGE, PAD, PTLM3, S_SEG


class PTLM4(PTLM3):
    def __init__(self, cells, letter_table, lengths, d=96, layers=2):
        super().__init__(cells, letter_table, lengths, d, layers)
        self.gate_feat = nn.Linear(3, 1)
        nn.init.zeros_(self.gate_feat.weight)
        nn.init.zeros_(self.gate_feat.bias)

    def gate_stats(self, b, pi, ok, uidx):
        B, T, U = pi.shape
        hmask = torch.zeros(B, T, U).scatter_add_(2, uidx.clamp_min(0)[:, None, :].expand(B, T, -1), ok.float()) > 0
        m_h = (b["q0"] * hmask).sum(-1).clamp_min(1e-8).log()
        ratio = (pi * pi / b["q0"].clamp_min(1e-4)).sum(-1).clamp_min(1e-8).log()
        match = (b["ind_k"] > 0).float()
        return torch.stack([m_h, ratio, match], -1)

    def forward(self, b, tilt=True):
        B = b["seg"].shape[0]
        ids = torch.cat([b["page"].reshape(-1), b["seg"].reshape(-1), b["U"].reshape(-1)])
        codes = self.encode_types(ids)
        npg, nsg = b["page"].numel(), b["seg"].numel()
        page_code = codes[:npg].view(B, P_PAGE, -1)
        seg_code = codes[npg : npg + nsg].view(B, S_SEG, -1)
        cand_code = codes[npg + nsg :].view(B, b["U"].shape[1], -1)
        page_tok = page_code + self.mark(b["page_marks"]) + self.page_pos(torch.arange(P_PAGE))[None]
        mem = torch.cat([self.null.expand(B, 1, -1), page_tok], 1)
        mem_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), b["page"] == PAD], 1)
        seg_tok = seg_code + self.mark(b["seg_marks"]) + self.seg_pos(torch.arange(S_SEG))[None]
        x = seg_tok
        causal = torch.triu(torch.ones(S_SEG, S_SEG, dtype=torch.bool), 1)
        for layer in self.layers:
            x = layer(x, mem, mem_pad, causal)
        h = self.norm(x)[:, FIRST_TARGET - 1 : S_SEG - 1]
        T = h.shape[1]
        keys = self.pk(torch.cat([page_tok, seg_tok], 1))
        scores = torch.einsum("btd,bpd->btp", self.pq(h), keys) / math.sqrt(self.d)
        uidx = torch.cat([b["page_uidx"], b["seg_uidx"]], 1)
        j = torch.arange(FIRST_TARGET, S_SEG)[:, None]
        seg_ok = torch.arange(S_SEG)[None, :] < j
        ok = torch.cat([torch.ones(T, P_PAGE, dtype=torch.bool), seg_ok], 1)[None] & (uidx >= 0)[:, None, :]
        scores = scores.masked_fill(~ok, -torch.inf)
        scores = torch.cat([scores, self.sink.expand(B, T, 1)], 2)
        alpha = torch.softmax(scores, 2)[..., :-1]
        pi = torch.zeros(B, T, b["U"].shape[1])
        pi.scatter_add_(2, uidx.clamp_min(0)[:, None, :].expand(B, T, -1), alpha * ok)
        # E7: the gate sees what it mixes
        gate_logit = self.gate(h).squeeze(-1) + self.gate_feat(self.gate_stats(b, pi, ok, uidx)).squeeze(-1)
        gamma = torch.sigmoid(gate_logit)
        k = b["ind_k"]
        eta = torch.sigmoid(self.ind_gate(h).squeeze(-1) + self.ind_k(k).squeeze(-1)) * (k > 0)
        eta = eta * 0.95 * (1 - EPS_SPELL - gamma).clamp_min(0)
        valid = b["valid"]
        local = 1 - EPS_SPELL - gamma - eta
        base = local[..., None] * b["q0"] + gamma[..., None] * pi + eta[..., None] * b["ind"] + EPS_SPELL * b["s"][:, None, :]
        logb = torch.log(base.clamp_min(1e-30)).masked_fill(~valid, -torch.inf)
        t_logb = torch.log((local * b["t_q0"] + EPS_SPELL * b["t_s"]).clamp_min(1e-30))
        if tilt:
            u = self.wu(h)
            v = self.wv(cand_code)
            r = torch.einsum("btd,bud->btu", u, v) / math.sqrt(self.d) + self.wf(b["feat"]).squeeze(-1)
        else:
            r = torch.zeros_like(logb)
        r = r.masked_fill(~valid, 0.0)
        logits = (logb + r).masked_fill(~valid, -torch.inf)
        log_z = torch.logsumexp(logits, 2)
        log_bc = torch.logsumexp(logb, 2)
        log_q_cand = logits - log_z[..., None] + log_bc[..., None]
        t_idx = b["t_idx"]
        in_c = t_idx >= 0
        gathered = log_q_cand.gather(2, t_idx.clamp_min(0)[..., None]).squeeze(-1)
        log_q_target = torch.where(in_c, gathered, t_logb)
        tgt_code = cand_code.gather(1, t_idx.clamp_min(0)[..., None].expand(-1, -1, cand_code.shape[-1]))
        sep_logits = self.sep(torch.cat([h, tgt_code], -1))
        return dict(log_q_target=log_q_target, log_q_cand=log_q_cand, in_c=in_c, sep_logits=sep_logits, h=h,
                    gamma=gamma, eta=eta, log_b_cand=logb)
