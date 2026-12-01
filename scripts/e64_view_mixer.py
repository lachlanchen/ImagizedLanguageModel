"""E64 (references/view_mixer_protocol.md): many counted views, mixed by units that learn while they read.
For each of three texts a new model (`ilm.mixer.Mixer`) reads the training text once and then the test
text, each sign predicted before it is learned from. Arms: as set; frozen after the training text; code
by frequency; without passage and stretch views; (Chinese) without content-sign views; (Chinese
Wikipedia) code by glyph shape, and by company and shape together. The reference compressor reads the
same texts. On MiniMind's text the learner is also joined to MiniMind with a fixed share.

    python3 scripts/e64_view_mixer.py en|zh|mm     one text, every arm; resumes from its partial file
    python3 scripts/e64_view_mixer.py              assemble references/evidence/e64_view_mixer/result.json
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402

EVID = ROOT / "references/evidence/e64_view_mixer"
WORK = ROOT / "data/e64"
BLOCK, DRAWS, SEED, SHARE = 512, 2000, 64, 0.2
P_ZH = [(0, ()), (0, (1,)), (0, (1, 2))]
P_EN = [(0, ()), (0, (1,)), (1, ())]
CHINESE = dict(views=dict(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=P_ZH, stretch=P_ZH), model=dict(bits=24, high=2, match_min=4, stretch_len=4096))
ENGLISH = dict(views=dict(orders=tuple(range(1, 9)), skips=[(2,), (3,), (2, 3), (1, 3), (1, 2, 4)], words=(1, 2, 3), page=P_EN, stretch=P_EN), model=dict(bits=24, high=0, match_min=8, stretch_len=4096))
COUNT_SYSTEM = dict(en=1.769, zh=5.405, mm=4.508)  # as registered: E57 (two layers with word images), reader_zh on test.npy, the count model of the baseline note


def english():
    import e47_english as e47

    train, test = e47.text_of("train"), e47.text_of("test")
    vocab = ["<new>"] + sorted(set(train))
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    return dict(train=enc(train), test=enc(test), n=len(vocab), text=(train, test), letter=mixer.letters_of(vocab), page_sign=index["\n"], set=ENGLISH)


def wikipedia():
    Z = ROOT / "data/zh_glyph"
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    train, test = np.load(Z / "train.npy").astype(np.int64), np.load(Z / "test.npy").astype(np.int64)
    return dict(train=train, test=test, n=len(omega), text=("".join(omega[i] for i in train), "".join(omega[i] for i in test)), letter=None, page_sign=omega.index("\n"), set=CHINESE, glyphs=Z / "glyphs.npy")


def minimind():
    M = ROOT / "data/minimind"
    train, test = (M / "train.txt").read_text(encoding="utf-8"), (M / "test_own.txt").read_text(encoding="utf-8")
    vocab = ["<new>"] + sorted(set(train))
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    return dict(train=enc(train), test=enc(test), n=len(vocab), text=(train, test), letter=None, page_sign=index["\n"], set=CHINESE)


TEXTS = dict(en=english, zh=wikipedia, mm=minimind)


def shape_vectors(path, n):
    """Each character's 32 by 32 picture, along the 64 main directions of all the pictures."""
    G = np.load(path)[:n].reshape(n, -1).astype(np.float64) / 255.0
    G -= G.mean(0)
    U, S, _ = np.linalg.svd(G, full_matrices=False)
    V = U[:, :64] * S[:64]
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


def reference(train, test):
    """The test text coded after the training text by zpaq 7.15 method 5: bits per character of the test text."""
    if shutil.which("zpaq") is None:
        return None
    size = []
    with tempfile.TemporaryDirectory() as d:
        for name, text in (("a", train), ("b", train + test)):
            Path(d, name + ".txt").write_text(text, encoding="utf-8")
            subprocess.run(["zpaq", "a", str(Path(d, name + ".zpaq")), str(Path(d, name + ".txt")), "-m5", "-t1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            size.append(os.path.getsize(Path(d, name + ".zpaq")))
    return (size[1] - size[0]) * 8 / len(test)


def network(text, window=512):
    """MiniMind2-Small as released: bits for every token of the text (windows of 512 tokens, each starting afresh), and the characters each token covers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    M = ROOT / "data/minimind"
    kept = WORK / "mm_network.npz"
    if kept.exists():
        z = np.load(kept)
        return z["off"], z["bits"]
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], np.asarray(enc["offset_mapping"])
    bos, bits = tok.bos_token_id, np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0, len(ids), window):
            piece = ids[s : s + window]
            logp = torch.log_softmax(model(torch.tensor([[bos] + piece])).logits[0].double(), -1)
            bits[s : s + len(piece)] = -logp[torch.arange(len(piece)), torch.tensor(piece)].numpy() / math.log(2)
    np.savez_compressed(kept, off=off, bits=bits)
    return off, bits


def interval(diff, weight, draws=DRAWS, seed=SEED):
    """Mean of sum(diff) / sum(weight) with a 95% interval, resampling the blocks."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(diff), size=(draws, len(diff)))
    stat = diff[pick].sum(1) / weight[pick].sum(1)
    return dict(mean=float(diff.sum() / weight.sum()), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))


def blocks(v, size=BLOCK):
    return np.add.reduceat(np.asarray(v, np.float64), np.arange(0, len(v), size))


def one_text(key):
    WORK.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    part = EVID / f"partial_{key}.json"
    done = json.loads(part.read_text()) if part.exists() else dict(arms={})
    D = TEXTS[key]()
    tr, te, n = D["train"], D["test"], D["n"]
    ids = np.concatenate([tr, te])
    counts = np.bincount(tr, minlength=n)
    company = None

    def tree_of(kind):
        nonlocal company
        if kind == "frequency":
            return mixer.tree_by_frequency(counts)
        if company is None and kind in ("company", "both"):
            company = mixer.neighbour_vectors(tr, n)
        if kind == "company":
            return mixer.tree_by_likeness(counts, company)
        shape = shape_vectors(D["glyphs"], n)
        return mixer.tree_by_likeness(counts, shape if kind == "shape" else np.concatenate([company, shape], axis=1))

    arms = dict(main=dict(), frozen=dict(frozen=True), frequency=dict(tree="frequency"), no_passage=dict(drop=("page", "stretch")))
    if key in ("zh", "mm"):
        arms["no_content"] = dict(drop=("recent", "recent_with_last"))
    if key == "zh":
        arms["shape"] = dict(tree="shape")
        arms["both"] = dict(tree="both")
    for name, change in arms.items():
        if name in done["arms"]:
            continue
        v = {k: w for k, w in D["set"]["views"].items() if k not in change.get("drop", ())}
        table = mixer.views(**v)
        t0 = time.process_time()
        m = mixer.Mixer(tree_of(change.get("tree", "company")), table, letter=D["letter"], content=mixer.content_signs(counts) if "recent" in v else None, page_sign=D["page_sign"], **D["set"]["model"])
        first = m.read(ids, 0, len(tr))
        bits = m.read(ids, len(tr), len(ids), learn=not change.get("frozen", False))
        cpu = time.process_time() - t0
        np.save(WORK / f"{key}_{name}.npy", bits.astype(np.float32))
        done["arms"][name] = dict(bits_per_character=float(bits.sum() / len(te)), training_text_bits_per_character=float(first.sum() / len(tr)), cpu_seconds=round(cpu, 1), views=int(len(table["chain"])), cells=int(m.start[-1]))
        del m
        part.write_text(json.dumps(done, indent=1) + "\n")
        print(key, name, done["arms"][name], flush=True)
    if "reference" not in done:
        done["reference"] = reference(*D["text"])
        part.write_text(json.dumps(done, indent=1) + "\n")
        print(key, "reference", done["reference"], flush=True)
    if key == "mm" and "network" not in done:
        off, bn = network(D["text"][1])
        bc = np.load(WORK / "mm_main.npy").astype(np.float64)
        owner = np.full(len(te), -1, np.int64)
        for k, (a, b) in enumerate(off):
            owner[a:b] = k
        for i in range(len(te) - 2, -1, -1):  # a character no token covers goes to the token after it
            if owner[i] < 0:
                owner[i] = owner[i + 1]
        owner[owner < 0] = len(bn) - 1
        bm = np.bincount(owner, weights=bc, minlength=len(bn))
        chars = np.bincount(owner, minlength=len(bn)).astype(np.float64)
        joined = -np.log2(SHARE * 2.0 ** (-bm) + (1 - SHARE) * 2.0 ** (-bn))
        np.savez_compressed(WORK / "mm_tokens.npz", learner=bm, network=bn, joined=joined, characters=chars)
        total = float(chars.sum())
        done["network"] = dict(tokens=int(len(bn)), characters=int(total), network_bits_per_character=float(bn.sum() / total), learner_bits_per_character=float(bm.sum() / total), share_of_the_learner=SHARE,
                               joined_bits_per_character=float(joined.sum() / total), better_of_the_two_at_each_token=float(np.minimum(bm, bn).sum() / total), share_of_tokens_where_the_learner_is_better=float((bm < bn).mean()),
                               joined_minus_network=interval(blocks(joined - bn), blocks(chars)))
        part.write_text(json.dumps(done, indent=1) + "\n")
        print(key, "network", done["network"], flush=True)
    done["characters"] = dict(training=int(len(tr)), test=int(len(te)), signs=int(n))
    part.write_text(json.dumps(done, indent=1) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    P = {k: json.loads((EVID / f"partial_{k}.json").read_text()) for k in TEXTS}
    res = dict(protocol="references/view_mixer_protocol.md", block=BLOCK, count_system=COUNT_SYSTEM, texts={})
    sums = {}
    for k, p in P.items():
        bits = {a: np.load(WORK / f"{k}_{a}.npy").astype(np.float64) for a in p["arms"]}
        w = blocks(np.ones(len(bits["main"])))
        for a, b in bits.items():
            sums[f"{k}_{a}"] = blocks(b)
        sums[f"{k}_characters"] = w
        diff = {a: interval(blocks(b - bits["main"]), w) for a, b in bits.items() if a != "main"}
        if "shape" in bits:
            diff["shape_minus_frequency"] = interval(blocks(bits["shape"] - bits["frequency"]), w)
        res["texts"][k] = dict(characters=p["characters"], arms=p["arms"], reference=p["reference"], arm_minus_main=diff, **({"network": p["network"]} if "network" in p else {}))
    T = res["texts"]
    main = {k: T[k]["arms"]["main"]["bits_per_character"] for k in T}
    below = lambda k: bool(main[k] <= COUNT_SYSTEM[k] - 0.15 and T[k]["reference"] is not None and main[k] < T[k]["reference"])
    net = T["mm"]["network"]
    res["predictions"] = dict(
        english=below("en"), chinese_wikipedia=below("zh"), minimind_text=below("mm"),
        likeness_in_the_code=bool(all(T[k]["arm_minus_main"]["frequency"]["mean"] >= 0.02 and T[k]["arm_minus_main"]["frequency"]["lo"] > 0 for k in ("zh", "mm"))),
        likeness_from_the_image_alone=bool(T["zh"]["arm_minus_main"]["shape_minus_frequency"]["hi"] < 0),
        the_passage=bool(all(T[k]["arm_minus_main"]["no_passage"]["mean"] >= 0.10 for k in ("zh", "mm"))),
        learning_while_reading=bool(all(T[k]["arm_minus_main"]["frozen"]["mean"] > 0 for k in T)),
        cost=bool(all(a["cpu_seconds"] < 900 for k in T for a in T[k]["arms"].values())),
        not_the_baselines_quality=bool(main["mm"] - net["network_bits_per_character"] >= 1.0),
        adds_to_the_baseline_on_its_own_text=bool(net["joined_bits_per_character"] <= net["network_bits_per_character"] - 0.10))
    p = res["predictions"]
    res["decisions"] = dict(the_view_mixer_replaces_the_count_system=bool(p["english"] and p["chinese_wikipedia"] and p["minimind_text"]), a_signs_image_carries_likeness_prediction_can_use=p["likeness_from_the_image_alone"])
    np.savez_compressed(EVID / "blocks.npz", **sums)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(main=main, reference={k: T[k]["reference"] for k in T}, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    one_text(sys.argv[1]) if len(sys.argv) > 1 else assemble()
