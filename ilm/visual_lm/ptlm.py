"""Page-tilted local memory writer (PTLM v1).

q(y | L, D) = b(y | L) exp r(y, L, D) * b(C) / sum_C b exp r   on a candidate set C,
q(y | L, D) = b(y | L)                                        elsewhere,
b = (1 - eps) q0 + eps s.

q0 is the deployed visual-run memory and s the spelling route
(`ptlm_memory`). The correction r reads the pictured page through letter
cells encoded by a CNN and an order-preserving run encoder: there is no
word-identity embedding row, so any spelling, seen or not, can be scored from
its pixels. r is zero-initialised, so an untrained writer is exactly the base.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm.ptlm_memory import MAX_RUN, PAD

P_PAGE, S_SEG, FIRST_TARGET = 192, 32, 3
N_TARGET = S_SEG - FIRST_TARGET
EPS_SPELL = 0.02
N_FEAT = 11
N_MARK = 8


# ---------------------------------------------------------------- batches


def build_batch(ex, idx, memory, log_spell, idf, run_lengths, page_source=None, generated=None, page_generated=None):
    """Numpy batch for examples `idx`.

    ex: dict of arrays page (E,P), page_marks, seg (E,S), seg_marks.
    page_source: optional array mapping each example to the example whose page
    it reads (the page-blind twin uses a fixed derangement across books).
    generated / page_generated: optional (B,S) / (B,P) bool marking runs the
    writer wrote itself; they are read but excluded from copy candidates and
    copy features (provenance mask).
    """
    src = idx if page_source is None else page_source[idx]
    page = ex["page"][src].astype(np.int64)
    page_marks = ex["page_marks"][src].astype(np.int64)
    true_page = ex["page"][idx].astype(np.int64)
    seg = ex["seg"][idx].astype(np.int64)
    seg_marks = ex["seg_marks"][idx].astype(np.int64)
    B = len(idx)
    gen = np.zeros_like(seg, bool) if generated is None else generated
    ctx = np.stack([seg[:, j - 3 : j] for j in range(FIRST_TARGET, S_SEG)], 1)  # (B,T,3)
    target = seg[:, FIRST_TARGET:]  # (B,T)
    cand = memory.candidates(ctx.reshape(-1, 3)).reshape(B, N_TARGET, -1)
    seg_copy = np.where(gen, -1, seg)
    page_copy = page if page_generated is None else np.where(page_generated, -1, page)
    pools = []
    for b in range(B):
        pool = np.concatenate([page_copy[b][page_copy[b] > PAD], seg_copy[b][seg_copy[b] > PAD],
                               cand[b][cand[b] >= 0].ravel()])
        pools.append(np.unique(pool))
    umax = max(len(p) for p in pools)
    U = np.zeros((B, umax), np.int64)
    umask = np.zeros((B, umax), bool)
    for b, p in enumerate(pools):
        U[b, : len(p)] = p
        umask[b, : len(p)] = True
    # copy statistics over the page (B,U)
    page_occ = page_copy[:, :, None] == U[:, None, :]
    page_count = page_occ.sum(1)
    pos = np.arange(P_PAGE)[None, :, None]
    page_last = np.where(page_occ, pos, -1).max(1)  # (B,U)
    # copy statistics over the segment prefix, strictly before each target
    seg_occ = seg_copy[:, :, None] == U[:, None, :]  # (B,S,U)
    seg_cum = np.cumsum(seg_occ, 1)
    seg_last_upto = np.maximum.accumulate(np.where(seg_occ, np.arange(S_SEG)[None, :, None], -1), 1)
    rows = np.arange(FIRST_TARGET, S_SEG) - 1  # history ends at j-1
    seg_count = seg_cum[:, rows, :]  # (B,T,U)
    seg_last = seg_last_upto[:, rows, :]
    j = np.arange(FIRST_TARGET, S_SEG)[None, :, None]
    dist_seg = np.where(seg_last >= 0, j - seg_last, 0)
    dist_page = np.where(page_last[:, None, :] >= 0, (P_PAGE - page_last)[:, None, :] + j, 0)
    dist = np.where(seg_last >= 0, dist_seg, dist_page)
    in_page = (page_count > 0)[:, None, :]
    in_seg = seg_count > 0
    in_cand = np.zeros((B, N_TARGET, umax), bool)
    for b in range(B):
        ci = np.searchsorted(U[b, : len(pools[b])], np.where(cand[b] >= 0, cand[b], U[b, 0]))
        hit = (cand[b] >= 0) & (U[b, ci] == cand[b])
        tt = np.broadcast_to(np.arange(N_TARGET)[:, None], cand[b].shape)
        in_cand[b, tt[hit], ci[hit]] = True
    valid = (in_page | in_seg | in_cand) & umask[:, None, :]
    # base probabilities on valid pairs
    bb, tt, uu = np.nonzero(valid)
    q0 = np.zeros(valid.shape)
    q0[bb, tt, uu] = memory.prob(ctx[bb, tt], U[bb, uu])
    ls = log_spell[U]  # (B,U)
    base = (1 - EPS_SPELL) * q0 + EPS_SPELL * np.exp(ls)[:, None, :]
    logb = np.where(valid, np.log(np.maximum(base, 1e-300)), -np.inf)
    logq0 = np.log(np.maximum(q0, 1e-13))
    feat = np.zeros(valid.shape + (N_FEAT,), np.float32)
    feat[..., 0] = np.where(valid, logb, 0) / 10
    feat[..., 1] = logq0 / 10
    feat[..., 2] = q0 == 0
    feat[..., 3] = (ls / np.maximum(1, run_lengths[U]))[:, None, :] / 3
    feat[..., 4] = in_page
    feat[..., 5] = np.log1p(page_count)[:, None, :] / 3
    feat[..., 6] = in_seg
    feat[..., 7] = np.log1p(seg_count) / 2
    feat[..., 8] = np.where(dist > 0, np.log1p(dist) / 5, 0)
    feat[..., 9] = (idf[U] / 7)[:, None, :]
    feat[..., 10] = (run_lengths[U] / 10)[:, None, :]
    # targets
    t_in = valid & (U[:, None, :] == target[:, :, None])
    t_idx = np.where(t_in.any(2), t_in.argmax(2), -1)
    t_q0 = memory.prob(ctx.reshape(-1, 3), target.reshape(-1)).reshape(B, N_TARGET)
    t_logb = np.log((1 - EPS_SPELL) * t_q0 + EPS_SPELL * np.exp(log_spell[target]))
    true_hist = (true_page[:, :, None] == target[:, None, :]).any(1)  # (B,T): target on the true page
    seg_prev = np.zeros((B, N_TARGET), bool)
    for t in range(N_TARGET):
        jj = FIRST_TARGET + t
        seg_prev[:, t] = (seg[:, :jj] == target[:, t : t + 1]).any(1)
    # v2 pointer support: candidate index of every copyable history position, the
    # static parts of the base, and the true history of each target (for the
    # absent-conditioned endpoint; the blind twin is scored against the true page too)
    page_uidx = np.full(page.shape, -1, np.int64)
    seg_uidx = np.full(seg.shape, -1, np.int64)
    for b in range(B):
        n = len(pools[b])
        for src, dst in ((page_copy[b], page_uidx[b]), (seg_copy[b], seg_uidx[b])):
            ok = src > PAD
            dst[ok] = np.searchsorted(U[b, :n], src[ok])
    tp = (true_page[:, :, None] == U[:, None, :]).any(1)  # (B,U)
    true_seg_cum = np.cumsum(seg[:, :, None] == U[:, None, :], 1)[:, rows, :] > 0
    # v3 exact visual induction: continuations of earlier exact matches of the
    # last k <= 3 runs (longest k with a match); contexts may include written
    # runs, continuations must be copyable source runs, strictly before the target
    hist = np.concatenate([page, seg], 1)  # (B, P+S) as read
    huidx = np.concatenate([page_uidx, seg_uidx], 1)
    L = hist.shape[1]
    shifted = [np.concatenate([np.full((B, i), -9), hist[:, : L - i]], 1) for i in (1, 2, 3)]
    ind = np.zeros((B, N_TARGET, umax))
    ind_k = np.zeros((B, N_TARGET), np.int64)
    qpos = np.arange(L)[None, :]
    for t in range(N_TARGET):
        jj = FIRST_TARGET + t
        before = (qpos < P_PAGE + jj) & (huidx >= 0)
        m = before.copy()
        found = np.zeros(B, np.int64)
        best = np.zeros((B, L), bool)
        for k in (1, 2, 3):
            ctx_run = seg[:, jj - k]
            m = m & (shifted[k - 1] == ctx_run[:, None]) & (ctx_run[:, None] > PAD)
            has = m.any(1)
            best[has] = m[has]
            found[has] = k
        ind_k[:, t] = found
        bb, qq = np.nonzero(best)
        np.add.at(ind, (bb, np.full(len(bb), t), huidx[bb, qq]), 1.0)
    tot = ind.sum(2, keepdims=True)
    ind = np.where(tot > 0, ind / np.maximum(tot, 1), 0.0)
    return dict(
        ind=ind, ind_k=ind_k,
        page=page, page_marks=page_marks, seg=seg, seg_marks=seg_marks, U=U, umask=umask,
        valid=valid, logb=logb, feat=feat, t_idx=t_idx, t_logb=t_logb, t_q0=t_q0,
        target=target, sep_target=seg_marks[:, FIRST_TARGET:], present=true_hist | seg_prev,
        in_page=true_hist, ctx=ctx,
        q0=q0, s=np.exp(ls), t_s=np.exp(log_spell[target]), page_uidx=page_uidx, seg_uidx=seg_uidx,
        true_hist=(tp[:, None, :] | true_seg_cum) & umask[:, None, :],
    )


def to_torch(batch):
    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = t.float() if t.dtype == torch.float64 else t
    return out


# ---------------------------------------------------------------- model


class LetterCNN(nn.Module):
    """32x32 letter cell -> letter code."""

    def __init__(self, dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(512, dim),
        )

    def forward(self, cells):
        return self.net(cells[:, None])


class RunEncoder(nn.Module):
    """Order-preserving code of a run from its letter cells (no word embedding)."""

    def __init__(self, letter_dim=32, hidden=64, dim=96):
        super().__init__()
        self.start = nn.Embedding(MAX_RUN, letter_dim)
        self.end = nn.Embedding(MAX_RUN, letter_dim)
        self.c1 = nn.Conv1d(letter_dim, hidden, 3, padding=1)
        self.c2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.length = nn.Embedding(MAX_RUN + 1, 2 * hidden)
        self.out = nn.Linear(2 * hidden, dim)

    def forward(self, letter_codes, ids, lengths):
        # ids: (N, L) letter addresses 1..52, lengths: (N,)
        N, L = ids.shape
        pos = torch.arange(L)[None].expand(N, L)
        mask = pos < lengths[:, None]
        rev = (lengths[:, None] - 1 - pos).clamp_min(0)
        x = letter_codes[ids.long()] + self.start(pos) + self.end(rev)
        x = x * mask[..., None]
        h = F.gelu(self.c1(x.transpose(1, 2)))
        h = F.gelu(self.c2(h)).transpose(1, 2)
        m = mask[..., None].float()
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
        return self.out(torch.cat([mean, mx], 1) + self.length(lengths.long()))


class Layer(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mem, mem_pad, causal):
        h = self.n1(x)
        x = x + self.self_attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        h = self.n2(x)
        x = x + self.cross(h, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
        return x + self.ff(self.n3(x))


class PTLM(nn.Module):
    def __init__(self, cells, letter_table, lengths, d=96, layers=2):
        super().__init__()
        self.register_buffer("cells", torch.as_tensor(cells, dtype=torch.float32))  # (53, 32, 32), row 0 blank
        self.register_buffer("letters", torch.as_tensor(letter_table, dtype=torch.int64))
        self.register_buffer("lengths", torch.as_tensor(lengths, dtype=torch.int64))
        self.d = d
        self.cnn = LetterCNN()
        self.runs = RunEncoder(dim=d)
        self.mark = nn.Embedding(N_MARK, d)
        self.seg_pos = nn.Embedding(S_SEG, d)
        self.page_pos = nn.Embedding(P_PAGE, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList(Layer(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.wu = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wf = nn.Linear(N_FEAT, 1)
        self.sep = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_MARK))
        nn.init.zeros_(self.wu.weight)
        nn.init.zeros_(self.wf.weight)
        nn.init.zeros_(self.wf.bias)

    def encode_types(self, ids):
        """Run codes for a 1-D tensor of run ids, bucketed by length for speed."""
        letter_codes = torch.cat([torch.zeros(1, 32), self.cnn(self.cells[1:])], 0)
        uniq, inv = torch.unique(ids, return_inverse=True)
        lens = self.lengths[uniq].clamp_min(1)
        codes = torch.zeros(len(uniq), self.d)
        for lo, hi in ((0, 4), (4, 8), (8, MAX_RUN)):
            sel = ((lens > lo) & (lens <= hi)).nonzero().squeeze(1)
            if len(sel):
                codes[sel] = self.runs(letter_codes, self.letters[uniq[sel], :hi], lens[sel])
        return codes[inv]

    def forward(self, b, tilt=True):
        B = b["seg"].shape[0]
        ids = torch.cat([b["page"].reshape(-1), b["seg"].reshape(-1), b["U"].reshape(-1)])
        codes = self.encode_types(ids)
        npg, nsg = b["page"].numel(), b["seg"].numel()
        page_code = codes[:npg].view(B, P_PAGE, -1)
        seg_code = codes[npg : npg + nsg].view(B, S_SEG, -1)
        cand_code = codes[npg + nsg :].view(B, b["U"].shape[1], -1)
        mem = page_code + self.mark(b["page_marks"]) + self.page_pos(torch.arange(P_PAGE))[None]
        mem = torch.cat([self.null.expand(B, 1, -1), mem], 1)
        mem_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), b["page"] == PAD], 1)
        x = seg_code + self.mark(b["seg_marks"]) + self.seg_pos(torch.arange(S_SEG))[None]
        causal = torch.triu(torch.ones(S_SEG, S_SEG, dtype=torch.bool), 1)
        for layer in self.layers:
            x = layer(x, mem, mem_pad, causal)
        h = self.norm(x)[:, FIRST_TARGET - 1 : S_SEG - 1]  # predicts seg[3..31]
        valid = b["valid"]
        logb = b["logb"]
        if tilt:
            u = self.wu(h)
            v = self.wv(cand_code)
            r = torch.einsum("btd,bud->btu", u, v) / math.sqrt(self.d) + self.wf(b["feat"]).squeeze(-1)
        else:
            r = torch.zeros_like(logb)
        r = r.masked_fill(~valid, 0.0)
        logits = (logb + r).masked_fill(~valid, -torch.inf)
        log_z = torch.logsumexp(logits, 2)
        log_bc = torch.logsumexp(logb.masked_fill(~valid, -torch.inf), 2)
        log_q_cand = logits - log_z[..., None] + log_bc[..., None]  # log q on C
        t_idx = b["t_idx"]
        in_c = t_idx >= 0
        gathered = log_q_cand.gather(2, t_idx.clamp_min(0)[..., None]).squeeze(-1)
        log_q_target = torch.where(in_c, gathered, b["t_logb"])
        tgt_code = cand_code.gather(1, t_idx.clamp_min(0)[..., None].expand(-1, -1, cand_code.shape[-1]))
        sep_logits = self.sep(torch.cat([h, tgt_code], -1))
        return dict(log_q_target=log_q_target, log_q_cand=log_q_cand, in_c=in_c, sep_logits=sep_logits, h=h)

    def loss(self, b):
        out = self.forward(b)
        nll = -out["log_q_target"][out["in_c"]].mean()
        sep = F.cross_entropy(out["sep_logits"][out["in_c"]], b["sep_target"][out["in_c"]])
        return nll + 0.2 * sep, out


class PTLM2(PTLM):
    """v2: the base measure contains a learned page pointer,
    b = (1 - eps - gamma) q0 + gamma pi + eps s, before the same restricted tilt."""

    def __init__(self, cells, letter_table, lengths, d=96, layers=2):
        super().__init__(cells, letter_table, lengths, d, layers)
        self.pq = nn.Linear(d, d, bias=False)
        self.pk = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 1)
        self.sink = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.2)  # gamma ~ 0.1 at start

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
        # pointer over copyable history positions, strictly before each target
        keys = self.pk(torch.cat([page_tok, seg_tok], 1))  # (B, P+S, d)
        scores = torch.einsum("btd,bpd->btp", self.pq(h), keys) / math.sqrt(self.d)
        uidx = torch.cat([b["page_uidx"], b["seg_uidx"]], 1)  # (B, P+S)
        j = torch.arange(FIRST_TARGET, S_SEG)[:, None]
        seg_ok = torch.arange(S_SEG)[None, :] < j  # (T, S)
        ok = torch.cat([torch.ones(T, P_PAGE, dtype=torch.bool), seg_ok], 1)[None] & (uidx >= 0)[:, None, :]
        scores = scores.masked_fill(~ok, -torch.inf)
        scores = torch.cat([scores, self.sink.expand(B, T, 1)], 2)
        alpha = torch.softmax(scores, 2)[..., :-1]
        pi = torch.zeros(B, T, b["U"].shape[1])
        pi.scatter_add_(2, uidx.clamp_min(0)[:, None, :].expand(B, T, -1), alpha * ok)
        gamma = torch.sigmoid(self.gate(h)).squeeze(-1)  # (B, T)
        eta, ind = self.extra_base(h, b)
        valid = b["valid"]
        local = 1 - EPS_SPELL - gamma - eta
        base = local[..., None] * b["q0"] + gamma[..., None] * pi + eta[..., None] * ind + EPS_SPELL * b["s"][:, None, :]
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
                    gamma=gamma, log_b_cand=logb)

    def extra_base(self, h, b):
        """Additional base component (v3 overrides); v2 adds nothing."""
        return torch.zeros(h.shape[:2]), torch.zeros(b["q0"].shape)

    def loss(self, b):
        out = self.forward(b)
        nll = -out["log_q_target"].mean()  # the pointer and gate also learn from targets outside C
        sep = F.cross_entropy(out["sep_logits"][out["in_c"]], b["sep_target"][out["in_c"]])
        return nll + 0.2 * sep, out


class PTLM3(PTLM2):
    """v3: an exact visual induction cache joins the base measure,
    b = (1 - eps - gamma - eta) q0 + gamma pi + eta iota + eps s."""

    def __init__(self, cells, letter_table, lengths, d=96, layers=2):
        super().__init__(cells, letter_table, lengths, d, layers)
        self.ind_gate = nn.Linear(d, 1)
        self.ind_k = nn.Embedding(4, 1)
        nn.init.zeros_(self.ind_gate.weight)
        nn.init.constant_(self.ind_gate.bias, -2.2)
        nn.init.zeros_(self.ind_k.weight)

    def extra_base(self, h, b):
        k = b["ind_k"]
        eta = torch.sigmoid(self.ind_gate(h).squeeze(-1) + self.ind_k(k).squeeze(-1)) * (k > 0)
        # stay inside the mass the pointer leaves, so the memory weight is never negative
        eta = eta * 0.95 * (1 - EPS_SPELL - torch.sigmoid(self.gate(h)).squeeze(-1)).clamp_min(0)
        return eta, b["ind"]


class PTLM2Token(PTLM2):
    """Token twin of v2 for the lexicon-as-table test: a learned embedding row per
    vocabulary run (plus one unknown row) replaces the pixel run encoder."""

    def __init__(self, cells, letter_table, lengths, d=96, layers=2):
        super().__init__(cells, letter_table, lengths, d, layers)
        del self.cnn, self.runs
        self.vocab_rows = len(letter_table)
        self.table = nn.Embedding(self.vocab_rows + 1, d)
        nn.init.normal_(self.table.weight, std=0.02)

    def encode_types(self, ids):
        return self.table(torch.where(ids < self.vocab_rows, ids, torch.full_like(ids, self.vocab_rows)))
