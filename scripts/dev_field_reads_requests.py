"""Development: do the vectors a learner formed while reading Chinese text know which historical form a cue means?

E74's learner read 298.8 million tokens of MiniMind's text once and learned a vector for every token (the field of
meaning images). No request for a historical form was ever shown to it as such. Here each cue (a word of the world
that a request might use in place of a form's name: the Shang dynasty for oracle bone script, cast vessels for
bronze) is given the nearest of five keys (讀音, 甲骨文, 金文, 篆書, 六書通) by the cosine of summed token vectors,
with the learned vectors and with the company vectors the learner started from. The cues were written before any
score was seen; the pool and the development split of the frozen requests are scored the same way. The test split
of the frozen requests is not read.

    python3 scripts/dev_field_reads_requests.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "references/evidence/word_graph_requests_v1/field_reads_chinese_cues.json"
KEYS = dict(sound="讀音", oracle="甲骨文", bronze="金文", seal="篆書", liushutong="六書通")
CUES = dict(
    sound=["念", "發音", "拼音", "聲調", "注音", "朗讀"],
    oracle=["商代", "殷墟", "卜辭", "龜甲", "獸骨", "占卜"],
    bronze=["青銅器", "鐘鼎", "銘文", "西周", "彝器", "鑄造"],
    seal=["小篆", "秦始皇", "李斯", "許慎", "說文解字", "刻石"],
    liushutong=["閔齊伋", "明代", "字書", "篆字彙編", "萬曆", "印譜"],
)


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "data/minimind/MiniMind2-Small")
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    z = np.load(ROOT / "data/e74/state/shape.npz")
    learned = np.asarray(z["fvec"], np.float64)
    from ilm import mixer

    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    start = mixer.neighbour_vectors(first, learned.shape[0], dim=learned.shape[1] // 2)
    counts = np.bincount(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[: 1 << 26], minlength=learned.shape[0]).astype(np.float64)
    idf = np.log((counts.sum() + 1) / (counts + 1))
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    res = dict(what="nearest of five keys by cosine of idf-weighted sums of token vectors; development; the test split of the frozen requests is not read",
               keys=KEYS, tokens_of_keys={k: [tok.decode([i]) for i in ids(v)] for k, v in KEYS.items()}, arms={})
    rows = json.loads((ROOT / "references/evidence/word_graph_requests_v1/requests.json").read_text())["requests"]
    zh = [r for r in rows if r["relation"] in KEYS and r["split"] != "test"]
    arms = [("learned_by_e74", unit(learned)), ("company_at_the_start", unit(start))]
    weights = ROOT / "data/minimind/MiniMind2-Small/model.safetensors"
    if weights.exists():  # for comparison: the token vectors of the network trained on the same text over several passes
        from safetensors.numpy import load_file

        arms.append(("minimind_token_embeddings", unit(np.asarray(load_file(str(weights))["model.embed_tokens.weight"], np.float64))))
    for name, vec in arms:
        emb = lambda s: unit(sum(idf[i] * vec[i] for i in ids(s)))
        keys = {k: emb(v) for k, v in KEYS.items()}
        pick = lambda s: max(keys, key=lambda k: float(emb(s) @ keys[k]))
        cue = {k: [pick(c) for c in cs] for k, cs in CUES.items()}
        out = dict(cues_right=sum(g == k for k, gs in cue.items() for g in gs), cues=sum(len(c) for c in CUES.values()), cues_by_form={k: sum(g == k for g in gs) for k, gs in cue.items()}, cue_choices=cue)
        for part, keep in (("pool_keeping_the_name", lambda r: r["part"] == "pool" and KEYS[r["relation"]] in r["text"]), ("pool_avoiding_the_name", lambda r: r["part"] == "pool" and KEYS[r["relation"]] not in r["text"]),
                           ("development_held", lambda r: r["part"] == "held"), ("development_matched", lambda r: r["part"] == "matched")):
            grp = [r for r in zh if keep(r)]
            out[part] = dict(n=len(grp), right=sum(pick(r["text"]) == r["relation"] for r in grp))
        res["arms"][name] = out
        print(name, {k: v for k, v in out.items() if k != "cue_choices"})
    res["chance_of_five"] = 0.2
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
