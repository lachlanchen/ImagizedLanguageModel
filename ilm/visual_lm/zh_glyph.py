"""Tied character lexicons for E4 (references/ilm_etymology_protocol.md).

Every lexicon returns a matrix E of shape (|Omega|, d + 1): column d is the
output bias, columns :d are the tied input/output vector. The body is the
same causal transformer for every arm.
"""

import math

import numpy as np
import torch
from torch import nn

D, LAYERS, HEADS, FF, CTX = 128, 4, 4, 512, 64


class GlyphEncoder(nn.Module):
    """f_theta(img): 4x4-patch conv, 3x3 conv, linear. Size independent of |Omega|."""

    def __init__(self, d=D):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 4, stride=4)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.lin = nn.Linear(32 * 4 * 4, d + 1)
        nn.init.normal_(self.lin.weight, std=0.02)
        nn.init.zeros_(self.lin.bias)
        self.act = nn.GELU()

    def forward(self, x):  # x: (n, 1, 32, 32) in [0, 1]
        h = self.act(self.c1(x))
        h = self.act(self.c2(h))
        return self.lin(h.flatten(1))


class TableLex(nn.Module):
    """One row per seen character plus UNK; UNK mass spread uniformly over unseen."""

    def __init__(self, seen, d=D):
        super().__init__()
        n = len(seen)
        self.register_buffer("row", torch.full((n,), int(seen.sum()), dtype=torch.long))
        self.row[torch.from_numpy(seen)] = torch.arange(int(seen.sum()))
        self.rows = nn.Parameter(torch.randn(int(seen.sum()) + 1, d + 1) * 0.02)
        self.n_unseen = int((~seen).sum())
        self.register_buffer("unseen", torch.from_numpy(~seen))

    def forward(self):
        return self.rows

    def logq_omega(self, logits):
        """logits over rows -> log q over Omega."""
        lp = torch.log_softmax(logits, -1)
        out = lp[:, self.row]
        return out - self.unseen.float() * math.log(self.n_unseen)


class GlyphLex(nn.Module):
    def __init__(self, glyphs, seen=None, d=D):
        super().__init__()
        self.register_buffer("img", torch.from_numpy(glyphs).float().div(255).unsqueeze(1))
        self.enc = GlyphEncoder(d)
        self.resid = None
        if seen is not None:  # GT arm: zero-initialised table residual for seen characters
            self.register_buffer("seen", torch.from_numpy(seen))
            self.resid = nn.Parameter(torch.zeros(int(seen.sum()), d + 1))

    def forward(self):
        E = self.enc(self.img)
        if self.resid is not None:
            E = E.index_put((self.seen.nonzero().squeeze(1),), self.resid, accumulate=True)
        return E

    @staticmethod
    def logq_omega(logits):
        return torch.log_softmax(logits, -1)


class EtymLex(nn.Module):
    """Sum of rows for the Kangxi radical, the first-level IDS components and the
    IDS operator; atomic or non-CJK characters use one row of their own."""

    def __init__(self, keys_per_char, n_keys, d=D):
        super().__init__()
        flat = [k for ks in keys_per_char for k in ks]
        offsets = np.cumsum([0] + [len(ks) for ks in keys_per_char[:-1]])
        self.register_buffer("flat", torch.tensor(flat, dtype=torch.long))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.bag = nn.EmbeddingBag(n_keys, d + 1, mode="sum")
        nn.init.normal_(self.bag.weight, std=0.02)

    def forward(self):
        return self.bag(self.flat, self.offsets)

    @staticmethod
    def logq_omega(logits):
        return torch.log_softmax(logits, -1)


def etym_keys(omega, ops, comps, radical, cjk_lo=0x4E00, cjk_hi=0xA000):
    keys, table = [], {}

    def key(k):
        if k not in table:
            table[k] = len(table)
        return table[k]

    for c, op, cs, r in zip(omega, ops, comps, radical):
        if len(c) == 1 and cjk_lo <= ord(c) < cjk_hi:
            ks = [key(("rad", int(r)))]
            if op:
                ks.append(key(("op", op)))
                ks.extend(key(("comp", x)) for x in cs)
            else:
                ks.append(key(("comp", c)))
        else:
            ks = [key(("char", c))]
        keys.append(ks)
    return keys, len(table)


class Body(nn.Module):
    def __init__(self, lex, d=D):
        super().__init__()
        self.lex = lex
        self.pos = nn.Embedding(CTX, d)
        layer = nn.TransformerEncoderLayer(d, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(torch.ones(CTX, CTX, dtype=torch.bool), 1))

    def forward(self, x_rows):
        """x_rows: (B, L) indices into the lexicon matrix. Returns logits over lexicon rows."""
        E = self.lex()
        L = x_rows.shape[1]
        h = E[x_rows, :-1] + self.pos(torch.arange(L))[None]
        h = self.norm(self.body(h, mask=self.causal[:L, :L], is_causal=True))
        return h @ E[:, :-1].T + E[:, -1]


class ChunkBody(nn.Module):
    """E12c: read two characters per position (a 32x64 patch), predict the next
    two with q(c1 | h) q(c2 | h, c1); both factors use the tied glyph lexicon."""

    def __init__(self, glyphs, d=D):
        super().__init__()
        self.lex = GlyphLex(glyphs)
        self.pair_lin = nn.Linear(32 * 4 * 8, d)
        nn.init.normal_(self.pair_lin.weight, std=0.02)
        nn.init.zeros_(self.pair_lin.bias)
        self.second = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.second.weight, std=0.02)
        self.pos = nn.Embedding(CTX // 2, d)
        layer = nn.TransformerEncoderLayer(d, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(torch.ones(CTX // 2, CTX // 2, dtype=torch.bool), 1))

    def read_pairs(self, ids):
        """ids: (B, P, 2) character ids -> (B, P, d) from the 32x64 patch images."""
        img = self.lex.img[ids.reshape(-1)].view(-1, 2, 1, 32, 32)
        patch = torch.cat([img[:, 0], img[:, 1]], dim=-1)  # (N, 1, 32, 64)
        enc = self.lex.enc
        h = enc.act(enc.c1(patch))
        h = enc.act(enc.c2(h))
        return self.pair_lin(h.flatten(1)).view(ids.shape[0], ids.shape[1], -1)

    def forward(self, pairs, first):
        """pairs: (B, P, 2) input pairs; first: (B, P) the true next first character.
        Returns logits for the next first and second characters, each (B, P, |Omega|)."""
        E = self.lex()
        P = pairs.shape[1]
        h = self.read_pairs(pairs) + self.pos(torch.arange(P))[None]
        h = self.norm(self.body(h, mask=self.causal[:P, :P], is_causal=True))
        l1 = h @ E[:, :-1].T + E[:, -1]
        h2 = self.norm2(h + self.second(E[first, :-1]))
        l2 = h2 @ E[:, :-1].T + E[:, -1]
        return l1, l2


class ChunkBodyK(nn.Module):
    """E63: read k characters per position (a 32 x 32k patch), spell the next k in turn:
    q(c1 | h) q(c2 | h, c1) ... q(ck | h, c1..ck-1); every factor uses the tied glyph lexicon."""

    def __init__(self, glyphs, k=4, d=D):
        super().__init__()
        self.k = k
        self.lex = GlyphLex(glyphs)
        self.patch_lin = nn.Linear(32 * 4 * 4 * k, d)
        nn.init.normal_(self.patch_lin.weight, std=0.02)
        nn.init.zeros_(self.patch_lin.bias)
        self.spelled = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(k - 1)])
        for lin in self.spelled:
            nn.init.normal_(lin.weight, std=0.02)
        self.pos = nn.Embedding(CTX // k, d)
        layer = nn.TransformerEncoderLayer(d, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(k)])
        self.register_buffer("causal", torch.triu(torch.ones(CTX // k, CTX // k, dtype=torch.bool), 1))

    def read_patches(self, ids):
        """ids: (B, P, k) character ids -> (B, P, d) from the 32 x 32k patch images."""
        img = self.lex.img[ids.reshape(-1)].view(-1, self.k, 1, 32, 32)
        patch = torch.cat([img[:, i] for i in range(self.k)], dim=-1)
        enc = self.lex.enc
        h = enc.act(enc.c2(enc.act(enc.c1(patch))))
        return self.patch_lin(h.flatten(1)).view(ids.shape[0], ids.shape[1], -1)

    def forward(self, patches, target):
        """patches: (B, P, k) input characters; target: (B, P, k) the next k characters (the earlier ones of each
        group are given while the later ones are spelled). Returns k logit tensors, each (B, P, |Omega|)."""
        E = self.lex()
        P = patches.shape[1]
        h = self.read_patches(patches) + self.pos(torch.arange(P))[None]
        h = self.body(h, mask=self.causal[:P, :P], is_causal=True)
        out, state = [], h
        for i in range(self.k):
            if i:
                state = state + self.spelled[i - 1](E[target[..., i - 1], :-1])
            out.append(self.norms[i](state) @ E[:, :-1].T + E[:, -1])
        return out
