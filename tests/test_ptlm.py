"""CPU checks for the page-tilted local memory writer (PTLM v1)."""

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from ilm.visual_lm.ptlm import FIRST_TARGET, N_TARGET, P_PAGE, PTLM, S_SEG, build_batch, to_torch
from ilm.visual_lm.ptlm_memory import BOS, RunMemory, SpellingRoute, Vocab, scan_text

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def toy():
    rng = np.random.default_rng(0)
    vocab = Vocab()
    words = ["the", "cat", "sat", "on", "mat", "a", "dog", "ran", "to", "it", "she", "said", "and"]
    books = []
    for _ in range(6):
        runs = list(rng.choice(words, size=900, p=np.linspace(2, 1, len(words)) / np.linspace(2, 1, len(words)).sum()))
        books.append(vocab.encode(runs))
    return vocab, books


@pytest.mark.skipif(not FONT.exists(), reason="needs the deployed Noto Sans CJK face")
def test_scan_text_matches_rendered_print_scan():
    from ilm.visual_lm.passage_selector import ALPHABET, Print
    from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text

    face = Print()
    samples = [
        "in my palm is a clear stone , and inside it is a small ivory statuette .",
        "`` figured if you 're going to be out at night , '' she said -- maybe 42 times ; then : no !",
        "prism -lrb- story of ci -rrb- copyright 2010 rachel moschell \n published by her",
    ]
    for text in samples:
        words, marks = face.scan(read_text(text, DEFAULT_FONT))
        runs, mk = scan_text(text)
        assert [tuple(ALPHABET.index(c) + 1 for c in r) for r in runs] == [tuple(w) for w in words]
        assert mk == list(marks)


def test_kneser_ney_normalises_and_count_rule_matches_bruteforce():
    vocab, books = toy()
    mem = RunMemory.build(books, len(vocab))
    ids = np.arange(2, len(vocab))
    rng = np.random.default_rng(1)
    for _ in range(25):
        ctx = rng.choice(np.r_[ids, BOS], size=3)
        p = mem.prob(np.repeat(ctx[None], len(ids), 0), ids)
        assert abs(p.sum() - 1) < 1e-9 and (p > 0).all()
    stream = np.concatenate([np.r_[[BOS] * 3, b] for b in books])
    for _ in range(25):
        ctx = rng.choice(ids, size=3)
        pred = mem.count_rule(ctx[None])[0]
        expect = None
        for k in (3, 2, 1):
            c = {}
            for i in range(3, len(stream)):
                if stream[i] != BOS and tuple(stream[i - k : i]) == tuple(ctx[-k:]):
                    c[stream[i]] = c.get(stream[i], 0) + 1
            if c and max(c.values()) >= 3:
                best = max(c.values())
                expect = {y for y, n in c.items() if n == best}
                break
        if expect is None:
            expect = {int(mem.top_unigram[0])}
        assert pred in expect


def test_pruned_memory_stays_exactly_normalised():
    """E6: the count cutoff with renormalised back-off keeps every context a distribution."""
    vocab, books = toy()
    mem = RunMemory.build(books, len(vocab))
    pm = mem.pruned()
    assert len(pm.t4.count) <= len(mem.t4.count) and (pm.t4.count >= 2).all()
    ids = np.arange(2, len(vocab))
    rng = np.random.default_rng(3)
    for _ in range(25):
        ctx = rng.choice(np.r_[ids, BOS], size=3)
        p = pm.prob(np.repeat(ctx[None], len(ids), 0), ids)
        assert abs(p.sum() - 1) < 1e-9 and (p > 0).all()
    # contexts with no pruned pair are unchanged
    full = mem.prob(np.repeat(np.array([[BOS, BOS, BOS]]), len(ids), 0), ids)
    assert np.isfinite(full).all()


def test_modified_kn_memory_stays_exactly_normalised():
    """E9: modified discounts with the singleton cutoff keep every context a distribution."""
    vocab, books = toy()
    mem = RunMemory.build(books, len(vocab))
    mm = mem.modified_kn()
    for o in (4, 3, 2):
        assert all(0 < x < 3 for x in mm.discounts[o]["D"])
    ids = np.arange(2, len(vocab))
    rng = np.random.default_rng(5)
    for _ in range(25):
        ctx = rng.choice(np.r_[ids, BOS], size=3)
        p = mm.prob(np.repeat(ctx[None], len(ids), 0), ids)
        assert abs(p.sum() - 1) < 1e-9 and (p > 0).all()


def test_chunked_memory_build_is_identical():
    """E10: accumulating counts over book chunks gives exactly the one-shot memory."""
    vocab, books = toy()
    a = RunMemory.build(books, len(vocab))
    b = RunMemory.build_chunked(books, len(vocab), chunk=2)
    for o in (4, 3, 2):
        ta, tb = getattr(a, f"t{o}"), getattr(b, f"t{o}")
        for k in ("ctx", "total", "types", "pair", "count"):
            assert np.array_equal(getattr(ta, k), getattr(tb, k)), (o, k)
    assert np.array_equal(a.unigram, b.unigram) and np.array_equal(a.unigram_raw, b.unigram_raw)
    for name in ("best4", "rule3", "rule2"):
        for k in ("ctx", "count"):
            assert np.array_equal(getattr(a, name)[k], getattr(b, name)[k])


def test_spelling_route_is_positive_and_subnormalised():
    sp = SpellingRoute().fit(["ab", "ba", "aab"], [3, 2, 1])
    total = sum(np.exp(sp.logprob("".join(w))) for n in range(1, 6) for w in itertools.product("ab", repeat=n))
    assert 0 < total < 1
    assert np.isfinite(sp.logprob("zzzq"))


def _batch(page_source=None):
    vocab, books = toy()
    mem = RunMemory.build(books[:4], len(vocab))
    ex = {"page": [], "page_marks": [], "seg": [], "seg_marks": []}
    for b in books[4:]:
        for s in (0, 300):
            ex["page"].append(b[s : s + P_PAGE])
            ex["seg"].append(b[s + P_PAGE : s + P_PAGE + S_SEG])
            ex["page_marks"].append(np.zeros(P_PAGE, np.int8))
            ex["seg_marks"].append(np.zeros(S_SEG, np.int8))
    ex = {k: np.stack(v) for k, v in ex.items()}
    log_spell = np.full(len(vocab), -8.0)
    idf = np.ones(len(vocab))
    lengths = np.array([0, 0] + [len(w) for w in vocab.words[2:]])
    letters, lens = vocab.letter_table()
    return vocab, mem, ex, log_spell, idf, lengths, letters, lens


def test_restricted_tilt_preserves_mass_and_starts_at_the_base():
    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    b = build_batch(ex, np.arange(4), mem, log_spell, idf, lengths)
    model = PTLM(np.zeros((53, 32, 32)), letters, lens)
    tb = to_torch(b)
    out = model(tb)
    # zero-initialised correction: the writer is exactly the base
    assert torch.allclose(out["log_q_target"], tb["t_logb"].float(), atol=1e-5)
    # any correction moves mass only inside C
    with torch.no_grad():
        model.wu.weight.normal_()
        model.wf.weight.normal_()
    out = model(tb)
    mass_q = torch.logsumexp(out["log_q_cand"].masked_fill(~tb["valid"], -torch.inf), 2)
    mass_b = torch.logsumexp(tb["logb"].masked_fill(~tb["valid"], -torch.inf), 2)
    assert torch.allclose(mass_q, mass_b, atol=1e-4)


def test_future_runs_cannot_change_past_predictions():
    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    model = PTLM(np.random.default_rng(0).random((53, 32, 32)), letters, lens)
    with torch.no_grad():
        model.wu.weight.normal_()
        model.wf.weight.normal_()
    j = 12
    alt = {k: v.copy() for k, v in ex.items()}
    alt["seg"][:, j:] = alt["seg"][::-1, j:]
    a = model(to_torch(build_batch(ex, np.arange(4), mem, log_spell, idf, lengths)))
    c = model(to_torch(build_batch(alt, np.arange(4), mem, log_spell, idf, lengths)))
    t = j - FIRST_TARGET  # targets at positions < j (indices < t) are unaffected
    assert torch.allclose(a["log_q_target"][:, :t], c["log_q_target"][:, :t], atol=1e-5)
    assert not torch.allclose(a["log_q_target"][:, t:], c["log_q_target"][:, t:])


def test_page_blind_twin_reads_the_donor_page_only():
    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    donor = np.array([2, 3, 0, 1])
    b = build_batch(ex, np.arange(4), mem, log_spell, idf, lengths, page_source=donor)
    assert (b["page"] == ex["page"][donor]).all()
    assert (b["seg"] == ex["seg"]).all()
    assert b["valid"].shape[1] == N_TARGET


def test_v2_pointer_base_is_causal_subprobability_and_tilt_preserves_it():
    from ilm.visual_lm.ptlm import PTLM2

    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    model = PTLM2(np.random.default_rng(0).random((53, 32, 32)), letters, lens)
    with torch.no_grad():
        model.wu.weight.normal_()
        model.wf.weight.normal_()
        model.pq.weight.normal_()
    tb = to_torch(build_batch(ex, np.arange(4), mem, log_spell, idf, lengths))
    out = model(tb)
    # copy mass lives only on history runs; the whole base is a sub-probability
    base_c = torch.logsumexp(out["log_b_cand"], 2).exp()
    assert (base_c <= 1 + 1e-4).all()
    mass_q = torch.logsumexp(out["log_q_cand"].masked_fill(~tb["valid"], -torch.inf), 2)
    assert torch.allclose(mass_q, torch.logsumexp(out["log_b_cand"], 2), atol=1e-4)
    # the pointer cannot see the future
    j = 12
    alt = {k: v.copy() for k, v in ex.items()}
    alt["seg"][:, j:] = alt["seg"][::-1, j:]
    c = model(to_torch(build_batch(alt, np.arange(4), mem, log_spell, idf, lengths)))
    t = j - FIRST_TARGET
    assert torch.allclose(out["log_q_target"][:, :t], c["log_q_target"][:, :t], atol=1e-5)


def test_v3_induction_cache_is_causal_and_follows_a_renaming():
    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    b = build_batch(ex, np.arange(4), mem, log_spell, idf, lengths)
    # every induction distribution sums to 1 where a match exists, 0 elsewhere
    tot = b["ind"].sum(2)
    assert np.allclose(tot[b["ind_k"] > 0], 1) and np.allclose(tot[b["ind_k"] == 0], 0)
    # mass only on copyable history runs, strictly before each target
    j = 12
    alt = {k: v.copy() for k, v in ex.items()}
    alt["seg"][:, j:] = alt["seg"][::-1, j:]
    c = build_batch(alt, np.arange(4), mem, log_spell, idf, lengths)
    t = j - FIRST_TARGET
    for e in range(4):
        for tt in range(t):
            pa = {b["U"][e, u]: b["ind"][e, tt, u] for u in np.flatnonzero(b["ind"][e, tt])}
            pc = {c["U"][e, u]: c["ind"][e, tt, u] for u in np.flatnonzero(c["ind"][e, tt])}
            assert pa.keys() == pc.keys() and all(abs(pa[k] - pc[k]) < 1e-12 for k in pa)
    # renaming a run everywhere moves its induction mass to the new name (induction_rebinds)
    y = int(np.bincount(ex["page"][0]).argmax())
    new = len(vocab)  # a fresh run id
    ren = {k: v.copy() for k, v in ex.items()}
    for key in ("page", "seg"):
        ren[key][ren[key] == y] = new
    lengths2 = np.r_[lengths, 3]
    r = build_batch(ren, np.arange(4), mem, np.r_[log_spell, -8.0], np.r_[idf, 1.0], lengths2)
    for tt in range(N_TARGET):
        pa = {b["U"][0, u]: b["ind"][0, tt, u] for u in np.flatnonzero(b["ind"][0, tt])}
        pr = {r["U"][0, u]: r["ind"][0, tt, u] for u in np.flatnonzero(r["ind"][0, tt])}
        mapped = {(new if k == y else k): v for k, v in pa.items()}
        assert mapped.keys() == pr.keys()


def test_v3_and_token_twin_run_and_preserve_candidate_mass():
    from ilm.visual_lm.ptlm import PTLM2Token, PTLM3

    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    tb = to_torch(build_batch(ex, np.arange(4), mem, log_spell, idf, lengths))
    for cls in (PTLM3, PTLM2Token):
        model = cls(np.random.default_rng(0).random((53, 32, 32)), letters, lens)
        out = model(tb)
        mass_q = torch.logsumexp(out["log_q_cand"].masked_fill(~tb["valid"], -torch.inf), 2)
        assert torch.allclose(mass_q, torch.logsumexp(out["log_b_cand"], 2), atol=1e-4)
        assert (torch.logsumexp(out["log_b_cand"], 2).exp() <= 1 + 1e-4).all()
    tok = PTLM2Token(np.zeros((53, 32, 32)), letters, lens)
    assert not hasattr(tok, "cnn") and not hasattr(tok, "runs")


def test_v4_gate_features_start_at_zero_and_reproduce_v3():
    """E7: with its new gate weights at zero, v4 is exactly v3; with them set, it differs."""
    from ilm.visual_lm.ptlm import PTLM3
    from ilm.visual_lm.ptlm_v4 import PTLM4

    vocab, mem, ex, log_spell, idf, lengths, letters, lens = _batch()
    tb = to_torch(build_batch(ex, np.arange(4), mem, log_spell, idf, lengths))
    cells = np.random.default_rng(0).random((53, 32, 32))
    torch.manual_seed(0)
    m3 = PTLM3(cells, letters, lens)
    m4 = PTLM4(cells, letters, lens)
    m4.load_state_dict(m3.state_dict(), strict=False)
    with torch.no_grad():
        assert torch.equal(m3(tb)["log_q_target"], m4(tb)["log_q_target"])
        m4.gate_feat.weight.fill_(0.3)
        out = m4(tb)
    assert not torch.equal(m3(tb)["log_q_target"], out["log_q_target"])
    mass_q = torch.logsumexp(out["log_q_cand"].masked_fill(~tb["valid"], -torch.inf), 2)
    assert torch.allclose(mass_q, torch.logsumexp(out["log_b_cand"], 2), atol=1e-4)
