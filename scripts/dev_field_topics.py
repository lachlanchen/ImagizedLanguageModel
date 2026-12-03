#!/usr/bin/env python3
"""Development, not a registered test: a second reading of the learner's field through shares of topics
(ilm/mixer_next.py, `field_topics`), on the first 2^n tokens of MiniMind's stream, against the frozen per-token
bits of E78's arm tok_svec_reset on the same tokens (the recipe E79 runs).

    nice -n 19 python3 -W ignore scripts/dev_field_topics.py same 20     # topics off: must reproduce E78's bits
    nice -n 19 python3 -W ignore scripts/dev_field_topics.py t16 24      # 16 topics, the first 2^24 tokens
    arms: same, t16, t64, t16v (the field's vectors also learn from the shares), t16s (slower steps), t16f (faster);
    h32, h64, h128 (so many hidden units read the field, `field_hidden`), h64s, h64f (their step slower, faster), h64t (with 16 topics), h64q, h64z, h64w (smaller steps of the questions on the units)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer_next as mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e78_scale_vectors as e78  # noqa: E402

OUT = ROOT / "data/dev/topics"
ARMS = dict(
    same=dict(),
    t16=dict(field_topics=16),
    t64=dict(field_topics=64),
    t16v=dict(field_topics=16, field_topic_vectors=True),
    t16s=dict(field_topics=16, field_topic_rate=0.005, field_topic_gate_rate=0.0025),
    t16f=dict(field_topics=16, field_topic_rate=0.08, field_topic_gate_rate=0.04),
    t4=dict(field_topics=4),
    # hidden units between the field and the questions (field_hidden)
    h32=dict(field_hidden=32),
    h64=dict(field_hidden=64),
    h128=dict(field_hidden=128),
    h64s=dict(field_hidden=64, field_hidden_in_rate=0.003),
    h64f=dict(field_hidden=64, field_hidden_in_rate=0.03),
    h64t=dict(field_hidden=64, field_topics=16),
    h64q=dict(field_hidden=64, field_hidden_rate=0.00015),  # the questions' step on the units an eighth of the default
    h64z=dict(field_hidden=64, field_hidden_rate=0.00015, field_hidden_in_rate=0.0),  # and the units' own readings fixed
    h64w=dict(field_hidden=64, field_hidden_rate=0.00004, field_hidden_in_rate=0.002),
)


def main(arm, log2):
    n_tok = 1 << log2
    OUT.mkdir(parents=True, exist_ok=True)
    ids, first, n, line_end = e69.stream("tok")
    counts = np.bincount(first, minlength=n)
    S = e64.CHINESE
    table = mixer.views(**S["views"])
    extra = dict(e78.FIELDS["tok_svec_reset"], field_vectors=mixer.neighbour_vectors(first, n, dim=e78.DIM), **ARMS[arm])
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n)), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=e78.BITS), **extra)
    base = np.load(ROOT / "data/e78/tok_svec_reset.npy", mmap_mode="r")
    got = np.zeros(n_tok, np.float32)
    step = min(1 << 20, n_tok)
    t0 = time.process_time()
    for a in range(0, n_tok, step):
        got[a : a + step] = m.read(ids, a, a + step)
        d = got[a : a + step].astype(np.float64) - np.asarray(base[a : a + step], np.float64)
        print(json.dumps(dict(arm=arm, signs=a + step, bits=round(float(got[a : a + step].mean()), 4), minus_e78=round(float(d.mean()), 4), largest=round(float(np.abs(d).max()), 5), cpu=round(time.process_time() - t0))), flush=True)
    np.save(OUT / f"{arm}_{log2}.npy", got)
    d = got.astype(np.float64) - np.asarray(base[:n_tok], np.float64)
    half = d[n_tok // 2 :]
    print(json.dumps(dict(arm=arm, tokens=n_tok, minus_e78_all=round(float(d.mean()), 4), minus_e78_second_half=round(float(half.mean()), 4),
                          se_second_half=round(float(half.reshape(-1, 1 << 14).mean(1).std(ddof=1) / np.sqrt(len(half) >> 14)), 4), cpu_seconds=round(time.process_time() - t0))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24)
