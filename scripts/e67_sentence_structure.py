"""E67 (references/sentence_structure_protocol.md): where a sentence stands, found by the learner and counted on.
Three learners (characters on Chinese Wikipedia; characters on MiniMind's text; MiniMind's tokens on MiniMind's
text), each without marks of structure, with the marks it finds for itself, and with marks given by hand.
Tables have 2^22 cells a view (2^24 for the larger views). Each arm reads the training text once and then the
test text, learning throughout.

    python3 scripts/e67_sentence_structure.py zh|mm|tok    one learner, three arms; resumes from its partial file
    python3 scripts/e67_sentence_structure.py              assemble references/evidence/e67_sentence_structure/result.json
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer, structure  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

EVID = ROOT / "references/evidence/e67_sentence_structure"
WORK = ROOT / "data/e67"
M = ROOT / "data/minimind"
BITS, SAMPLE, CHARGE, SHARE = 22, 1 << 20, math.log2(1114112), 0.2


def material(key):
    """Signs of the training and test text, the text of every sign, the sign that ends a line, and the test text's characters."""
    if key == "tok":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
        text = (M / "test_own.txt").read_text(encoding="utf-8")
        return dict(train=np.load(M / "train_tokens.npy").astype(np.int64), test=np.asarray(tok(text, add_special_tokens=False)["input_ids"], np.int64), n=len(tok),
                    strings=[tok.decode([i]) for i in range(len(tok))], line_end=tok("\n", add_special_tokens=False)["input_ids"][0], characters=len(text), unknown=0)
    D = e64.TEXTS[key]()
    if key == "zh":
        strings = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
    else:
        strings = ["<new>"] + sorted(set((M / "train.txt").read_text(encoding="utf-8")))
    return dict(train=D["train"], test=D["test"], n=D["n"], strings=strings, line_end=D["page_sign"], characters=len(D["test"]), unknown=int((D["test"] == 0).sum()) if key == "mm" else 0)


def one(key):
    WORK.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    part = EVID / f"partial_{key}.json"
    done = json.loads(part.read_text()) if part.exists() else dict(arms={})
    D = material(key)
    tr, te, n, strings = D["train"], D["test"], D["n"], D["strings"]
    ids = np.concatenate([tr, te])
    counts = np.bincount(tr, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    S = e64.CHINESE
    extra = CHARGE * D["unknown"] / D["characters"]  # characters the training text never showed, as in E64
    if "found" not in done:
        t0 = time.process_time()
        found = structure.find_trackers(tr[:SAMPLE], tree, counts)
        done["finding_cpu_seconds"] = round(time.process_time() - t0, 1)
        done["found"] = {k: [dict(depth=int(c["depth"]), share=float(c["share"]), saved=float(c["saved"]), signs=int(len(c["members"])), members=[int(i) for i in c["members"]],
                                  most_frequent=[strings[i] for i in sorted(c["members"], key=lambda i: -counts[i])[:12]]) for c in found[k]] for k in ("since", "after")}
        done["candidates"] = int(found["candidates"])
        part.write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n")
    found = {k: [dict(members=np.array(c["members"], np.int64), depth=c["depth"], share=c["share"], saved=c["saved"]) for c in done["found"][k]] for k in ("since", "after")}
    for name in ("none", "found", "given"):
        if name in done["arms"]:
            continue
        aux, views = (None, []) if name == "none" else structure.tracker_marks(ids, found, n) if name == "found" else structure.hand_marks(ids, strings)
        table = mixer.views(**S["views"], aux=views)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=D["line_end"], **dict(S["model"], bits=BITS))
        first = m.read(ids, 0, len(tr), aux=aux)
        got = m.read(ids, len(tr), len(ids), aux=aux)
        cpu = time.process_time() - t0
        cells = int(m.start[-1])
        del m
        np.save(WORK / f"{key}_{name}.npy", got.astype(np.float32))
        done["arms"][name] = dict(bits_per_character=float(got.sum() / D["characters"]) + extra, training_text_bits_per_sign=float(first.mean()), views=int(len(table["chain"])), cells=cells, cpu_seconds=round(cpu, 1))
        part.write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n")
        print(key, name, done["arms"][name], flush=True)
    done["characters"] = D["characters"]
    done["signs_read"] = dict(training=int(len(tr)), test=int(len(te)))
    part.write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    names = dict(zh="characters, Chinese Wikipedia", mm="characters, MiniMind's text", tok="MiniMind's tokens, MiniMind's text")
    res = dict(protocol="references/sentence_structure_protocol.md", cells_log2=BITS, learners={})
    sums = {}
    for key in names:
        p = json.loads((EVID / f"partial_{key}.json").read_text())
        bits = {a: np.load(WORK / f"{key}_{a}.npy").astype(np.float64) for a in ("none", "found", "given")}
        w = e64.blocks(np.full(len(bits["none"]), p["characters"] / len(bits["none"])))
        d = {a: e64.interval(e64.blocks(bits[a] - bits["none"]), w) for a in ("found", "given")}
        for a, b in bits.items():
            sums[f"{key}_{a}"] = e64.blocks(b)
        marks = "。，" if key != "tok" else None
        holds = any(any(s.strip() in ("。", "，") for s in c["most_frequent"]) for c in p["found"]["since"])
        res["learners"][key] = dict(name=names[key], characters=p["characters"], signs_read=p["signs_read"], arms=p["arms"], minus_none=d, share_of_the_given_gain=float(d["found"]["mean"] / d["given"]["mean"]) if d["given"]["mean"] else None,
                                    found={k: [{x: c[x] for x in ("depth", "share", "saved", "signs", "most_frequent")} for c in p["found"][k]] for k in ("since", "after")},
                                    a_since_class_holds_the_full_stop_or_comma=bool(holds), candidates=p["candidates"], finding_cpu_seconds=p["finding_cpu_seconds"])
    # the token learner joined with MiniMind (a model: both give every next token a probability)
    bn = np.load(e64.WORK / "mm_network.npz")["bits"]
    chars = res["learners"]["tok"]["characters"]
    join = lambda x: -np.log2(SHARE * 2.0 ** (-x) + (1 - SHARE) * 2.0 ** (-bn))
    tb = {a: np.load(WORK / f"tok_{a}.npy").astype(np.float64) for a in ("none", "found", "given")}
    w = e64.blocks(np.full(len(bn), chars / len(bn)))
    res["joined_with_minimind"] = dict(network_bits_per_character=float(bn.sum() / chars), share_of_the_learner=SHARE, joined={a: float(join(b).sum() / chars) for a, b in tb.items()},
                                       found_minus_none=e64.interval(e64.blocks(join(tb["found"]) - join(tb["none"])), w), gain_over_the_network={a: float((bn.sum() - join(b).sum()) / chars) for a, b in tb.items()})
    L = res["learners"]
    res["predictions"] = dict(chinese_wikipedia_characters=bool(L["zh"]["minus_none"]["found"]["mean"] <= -0.05 and L["zh"]["minus_none"]["found"]["hi"] < 0),
                              minimind_characters=bool(L["mm"]["minus_none"]["found"]["mean"] <= -0.04 and L["mm"]["minus_none"]["found"]["hi"] < 0),
                              minimind_tokens=bool(L["tok"]["minus_none"]["found"]["mean"] <= -0.05 and L["tok"]["minus_none"]["found"]["hi"] < 0),
                              finding_is_nearly_as_good_as_being_told=bool(all((L[k]["share_of_the_given_gain"] or 0) >= 0.6 for k in L)),
                              what_is_found_is_punctuation=bool(all(L[k]["a_since_class_holds_the_full_stop_or_comma"] for k in L)),
                              closer_to_the_baseline=bool(res["joined_with_minimind"]["found_minus_none"]["hi"] < 0),
                              cost=bool(all(L[k]["finding_cpu_seconds"] < 600 and all(a["cpu_seconds"] < 900 for a in L[k]["arms"].values()) for k in L)))
    p = res["predictions"]
    res["decisions"] = dict(the_state_of_a_sentence_can_be_found_and_counted_on=bool(p["chinese_wikipedia_characters"] and p["minimind_characters"] and p["minimind_tokens"] and p["finding_is_nearly_as_good_as_being_told"]))
    np.savez_compressed(EVID / "blocks.npz", **sums)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(arms={k: {a: v["bits_per_character"] for a, v in L[k]["arms"].items()} for k in L}, share={k: L[k]["share_of_the_given_gain"] for k in L}, joined=res["joined_with_minimind"], predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    one(sys.argv[1]) if len(sys.argv) > 1 else assemble()
