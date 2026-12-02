"""Development (not a registered test): what a learner needs when the text is large. The token learner of E65
(MiniMind's tokens, the settings of E64 for Chinese) reads the first tokens of MiniMind's pretraining text once,
with tables a quarter the size, and its loss is taken on the last half of what it read. Arms:
    base      the views of E64 (the last 1 to 5 tokens, ...)
    longer    the last 1 to 8 tokens
    chain     the same memory laid out otherwise: four times the cells for the views of the last 2 to 5 tokens, a quarter for every view that joins
              a mark (a content token met earlier, the passage, the stretch) with the last tokens
    topicK    the same with vectors of the passages a sign stands in (random indexing) in place of its company
    meaningK  views of the class of the passage's meaning (its content signs' vectors of company superposed, cut by K hyperplanes)
    fieldR    a field of the signs' company vectors decaying at four time scales, read at each question by a unit learning at R/1000
              (tfieldR: vectors by the passages a sign stands in; bfieldR: both)
    gateD     with a field: a second readout of it for each kind of last sign (branch at depth D)
    learnK_R  with a field: the vectors of the last K signs learn, step R/1000 (default 10)
    scales5   with a field: a fifth time scale, 0.999
    dimD      with a field: company vectors of D numbers a side (64 by default)
    reset     with a field: it starts afresh after each passage-ending sign
    sgain     with a field: a third readout whose weights are scaled by a learned gain vector of the last sign
    sgain2    the same through the gain vectors of the last two signs, multiplied
    svec      with a field: a vector for each sign at each time scale (all start from the sign's one vector)
    attnH_W_R with a field: H heads of attention (the last sign chooses which of the last W signs speak; step R/1000)
    pairsB    with a field: pairs of neighbouring signs add learned vectors of their own (2^B, hashed)
    triplesB  with a field: runs of three neighbouring signs, the same
    glyph     with a field over characters (chars): each character's vector is its 32-by-32 picture (Noto Sans CJK SC)
              along the 64 main directions of all the pictures; cglyph: that beside its company
    bldD      with bag: each passage sign's evidence kept apart by the kind of the last sign (its branch at depth D)
    opening   views of how the passage began (its first and second sign), alone and with the last signs
    bag       the last 32 (bag16: 16) different content tokens of the passage superposed (`bag=`); with wide, whatever passage they stood in
    admit     compact, and a sign that would take the place of a cell that has counted more than once lowers its count instead
    facts     memories of what followed the last 6, 8 and 12 tokens (one cell a context: the token and how often)
    compact   an unbranched tail of a context's questions kept in one cell (`compact=True`): the same counts in fewer cells
An arm is one of these or several joined by "+", e.g. compact+longer; with "+chars" the learner reads MiniMind's characters
(data/e65/ids.raw, the stream of E65's first learner) in place of its tokens.
    python3 scripts/dev_facts_at_scale.py <arm> [log2 of the tokens read, default 25] [bits, default 22]
Only the first 2^26 tokens of the stream are ever read here; the later stretches are kept for a registered test.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

M, E, WORK = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/dev/facts"
RUNS = (6, 8, 12)


def topic_vectors(ids, n, line, dim=64, seed=0):
    """Each sign the sum of a random vector for every passage it stands in (once a passage), so that signs met in the same passages get like vectors."""
    from scipy import sparse

    passage = np.concatenate([[0], np.cumsum(ids[:-1] == line)])
    pairs = np.unique(passage.astype(np.int64) * n + ids)
    rows, cols = pairs % n, pairs // n
    A = sparse.csr_matrix((np.ones(len(pairs)), (rows, cols)), shape=(n, int(passage[-1]) + 1))
    R = np.random.default_rng(seed).standard_normal((int(passage[-1]) + 1, dim))
    return np.asarray(A @ R)


def glyph_vectors():
    """For each of MiniMind's characters (the vocabulary of the character stream), its picture: rendered at 32 by 32 in
    Noto Sans CJK SC as for E4, along the 64 main directions of all the pictures, each of length one. Kept in data/dev/facts."""
    out = ROOT / "data/dev/facts/mm_glyph_vectors.npy"
    if out.exists():
        return np.load(out)
    sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_zh_glyph as pz
    import e64_view_mixer as e64v

    vocab = ["<new>"] + sorted(set((ROOT / "data/minimind/train.txt").read_text(encoding="utf-8")))
    imgs = pz.render([pz.OTHER if c == "<new>" else c for c in vocab])
    tmp = ROOT / "data/dev/facts/mm_glyphs.npy"
    np.save(tmp, imgs if not isinstance(imgs, tuple) else imgs[0])
    v = e64v.shape_vectors(tmp, len(vocab))
    np.save(out, v)
    return v


def main():
    arm, lg, bits = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25, int(sys.argv[3]) if len(sys.argv) > 3 else 22
    assert lg <= 26
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    WORK.mkdir(parents=True, exist_ok=True)
    parts = arm.replace("both", "longer+facts").split("+")
    if "chars" in parts:  # MiniMind's characters: the stream, the code from its first 8,388,606 characters, and the line end, as in E65
        stream = json.loads((E / "stream.json").read_text())
        if (E / "ids.raw").exists():
            ids = np.array(np.memmap(E / "ids.raw", dtype=np.int64, mode="r")[: 1 << lg])
        else:  # E65's character ids were removed for the disk (data/e65/IDS_DELETED.txt): the same first 17.4 million, rebuilt from the head of the file
            ids = np.load(ROOT / "data/dev/facts/mm_chars_head.npy")[: 1 << lg]
            assert len(ids) == 1 << lg, "only the first 17.4 million characters are at hand"
        first = ids[:8388606]
        vocab = ["<new>"] + sorted(set((M / "train.txt").read_text(encoding="utf-8")))
        info = dict(signs=stream["signs"], line_end_token=vocab.index("\n"))
    else:
        info = json.loads((E / "tokens.json").read_text())
        ids = np.array(np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")[: 1 << lg])  # a copy: the library wants an array it may write to
        first = np.load(M / "train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=info["signs"])
    S = e64.CHINESE
    v = dict(S["views"])
    extra = {}
    assert all(x in ("base", "longer", "facts", "compact", "admit", "chain", "bag", "bag16", "wide", "chars", "opening", "meaning8", "meaning12", "topic6", "topic8", "topic12", "bld4", "bld6") or "field" in x or x.startswith(("gate", "learn")) or x in ("scales5", "reset", "glyph", "cglyph", "sgain", "sgain2", "svec") or x.startswith(("dim", "pairs", "triples", "attn")) for x in parts)
    if "longer" in parts:
        v["orders"] = tuple(range(1, 9))
    if "facts" in parts:
        extra["runs"] = RUNS
    if "compact" in parts:
        extra["compact"] = True
    if "bag" in parts:  # the last 32 different content tokens of the passage, superposed
        extra.update(bag=32, bag_bits=24)
    if "bag16" in parts:
        extra.update(bag=16, bag_bits=24)
    for x in parts:
        if x.startswith(("field", "tfield", "bfield")):  # a field of the signs' vectors at four time scales, read by a learned unit at each question
            kind, rate = x[: x.index("field") + 5], int(x[x.index("field") + 5:]) / 1000
            vec = mixer.neighbour_vectors(first, info["signs"]) if kind == "field" else topic_vectors(first, info["signs"], info["line_end_token"]) if kind == "tfield" else np.concatenate([mixer.neighbour_vectors(first, info["signs"]), topic_vectors(first, info["signs"], info["line_end_token"])], axis=1)
            extra.update(field_vectors=vec, field_scales=(0.5, 0.9, 0.98, 0.995), field_rate=rate)
        if x.startswith("gate"):  # with a field: a second readout per kind of last sign (its branch at this depth)
            extra["field_gate_depth"] = int(x[4:])
        if x.startswith("dim") and "field_vectors" in extra:  # with a field: company vectors of D numbers a side instead of 64
            extra["field_vectors"] = mixer.neighbour_vectors(first, info["signs"], dim=int(x[3:]))
        if x in ("glyph", "cglyph") and "chars" in parts and "field_vectors" in extra:  # with a field over characters: vectors from each character's picture (alone, or beside its company)
            g = glyph_vectors()
            extra["field_vectors"] = g if x == "glyph" else np.concatenate([extra["field_vectors"], g], axis=1)
        if x.startswith("triples"):  # with a field: runs of three neighbouring signs add learned vectors of their own (2^B)
            extra["field_triples"] = int(x[7:])
        if x.startswith("pairs"):  # with a field: pairs of neighbouring signs add learned vectors of their own (2^B in a hashed table)
            extra["field_pairs"] = int(x[5:])
        if x == "sgain":  # with a field: a third readout through a gain vector of the last sign
            extra["field_sign_gain"] = True
        if x == "sgain2":  # the same through the gain vectors of the last two signs, multiplied
            extra["field_sign_gain"] = 2
        if x.startswith("attn"):  # with a field: attnH_W_R: H heads of attention over the last W signs (default 64), step R/1000 (default 10)
            h, _, rest = x[4:].partition("_")
            w, _, r = rest.partition("_")
            extra.update(field_attention=int(h), field_attention_window=int(w) if w else 64, field_attention_rate=int(r) / 1000 if r else 0.01)
        if x == "svec":  # with a field: every sign has a vector of its own for each time scale
            extra["field_scale_vectors"] = True
        if x == "reset":  # with a field: it starts afresh after each passage-ending sign
            extra["field_reset"] = True
        if x == "scales5":  # with a field: a fifth, slower time scale (about 1,000 signs)
            extra["field_scales"] = (0.5, 0.9, 0.98, 0.995, 0.999)
        if x.startswith("learn"):  # with a field: the vectors of the last K signs learn (learnK or learnK_R, R the step in 1/1000)
            k, _, r = x[5:].partition("_")
            extra.update(field_learn=int(k), field_vector_rate=int(r) / 1000 if r else 0.01)
        if x.startswith("bld"):  # each passage sign's evidence kept by the kind of the last sign
            extra["bag_last_depth"] = int(x[3:])
    if "wide" in parts:  # the content tokens counted whatever passage they stood in
        extra["bag_passage"] = False
    if "admit" in parts:  # compact cells, and a newcomer ages a resident cell instead of taking its place
        extra["compact"] = 2
    aux = None
    if "opening" in parts:  # marks of how the passage began: its first and its second sign (the genre of a record is set at its start)
        line = info["line_end_token"]
        starts = np.flatnonzero(ids == line) + 1
        begin = np.zeros(len(ids), np.int64)
        begin[starts[starts < len(ids)]] = starts[starts < len(ids)]
        begin = np.maximum.accumulate(begin)  # where the current passage began
        pos = np.arange(len(ids))
        aux = np.zeros((len(ids), 2), np.int64)
        aux[:, 0] = np.where(pos > begin, ids[np.minimum(begin, len(ids) - 1)] + 1, 0)  # known once the first sign has been read
        aux[:, 1] = np.where(pos > begin + 1, ids[np.minimum(begin + 1, len(ids) - 1)] + 1, 0)
        v["aux"] = [((0,), 0, ()), ((0,), 0, (1,)), ((0, 1), 0, ()), ((0, 1), 0, (1,)), ((0,), 0, (1, 2))]
    for x in parts:
        if x.startswith("topic"):  # the same, the signs' vectors made from the passages they stand in (random indexing): signs of one topic get like vectors
            v["meaning"] = [(), (1,), (1, 2)]
            extra.update(meaning_vectors=topic_vectors(first, info["signs"], info["line_end_token"]), meaning_bits=int(x[5:]))
        if x.startswith("meaning"):  # the passage's content signs superposed by their vectors of company, cut into 2^k classes
            v["meaning"] = [(), (1,), (1, 2)]
            extra.update(meaning_vectors=mixer.neighbour_vectors(first, info["signs"]), meaning_bits=int(x[7:]))
    table = mixer.views(**v)
    if "chain" in parts:  # the same memory laid out otherwise
        order = (table["offs"] > 0).sum(1)
        with_mark = (table["auxc"] < 0).any(1) & (order > 0)  # a content token met earlier, the passage or the stretch, together with the last tokens
        extra["more_bits"] = [2 if (table["chain"][i] == 1 and order[i] >= 2) else (-2 if with_mark[i] else 0) for i in range(len(order))]
    t0 = time.process_time()
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, info["signs"])), table, content=mixer.content_signs(counts), page_sign=info["line_end_token"], **dict(S["model"], bits=bits), **extra)
    print(json.dumps(dict(arm=arm, cells=int(m.start[-1]), megabytes=round(int(m.start[-1]) * 4 / 1e6))), flush=True)
    got = np.zeros(len(ids), np.float32)
    step = 1 << 22
    for a in range(0, len(ids), step):
        got[a : a + step] = m.read(ids, a, a + step, aux=aux)
        print(json.dumps(dict(arm=arm, tokens=a + step, last=round(float(got[a : a + step].mean()), 4), cpu_seconds=round(time.process_time() - t0))), flush=True)
    np.save(WORK / f"{arm}_{lg}_{bits}.npy", got)
    half = len(ids) // 2
    rec = dict(arm=arm, tokens=len(ids), bits=bits, second_half_bits_per_token=round(float(got[half:].mean()), 4), last_eighth=round(float(got[-(len(ids) // 8) :].mean()), 4), cpu_seconds=round(time.process_time() - t0))
    print(json.dumps(rec), flush=True)
    with open(WORK / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
