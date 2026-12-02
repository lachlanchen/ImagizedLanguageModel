"""E74 (references/field_at_scale_protocol.md): E70's learner with the field of meaning images (E72), its vectors
learned while reading (E73) and 128 numbers a side (E75), over the same 298.8 million tokens of MiniMind's pretraining
text, once; against E70.

    python3 -W ignore scripts/e74_field_at_scale.py run   the pass; resumes from data/e74/state
    python3 -W ignore scripts/e74_field_at_scale.py       assemble references/evidence/e74_field_at_scale/result.json
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e68_memory_used_better as e68  # noqa: E402
import e70_best_learner_at_scale as e70  # noqa: E402
import e73_vectors_learned as e73  # noqa: E402

M, E65, E70, WORK = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e70", ROOT / "data/e74"
EVID = ROOT / "references/evidence/e74_field_at_scale"
SAVE_EVERY, SLICE, STRETCH, SHARES = 1 << 25, 262145, 1 << 25, (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
OPENING, BAG, FIELD, DIM = e70.OPENING, e70.BAG, e73.FIELD, 128


def new_model(info):
    first = np.load(M / "train_tokens.npy").astype(np.int64)  # the tokens of the first 8,388,606 characters, as in E65
    counts = np.bincount(first, minlength=info["signs"])
    S = e64.CHINESE
    table = mixer.views(**S["views"], opening=OPENING)
    vec = mixer.neighbour_vectors(first, info["signs"])
    return mixer.Mixer(mixer.tree_by_likeness(counts, vec), table, content=mixer.content_signs(counts), page_sign=info["line_end_token"],
                       compact=2, more_bits=e68.layout(table), **BAG, **S["model"], field_vectors=mixer.neighbour_vectors(first, info["signs"], dim=DIM), **FIELD)


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    info = json.loads((E65 / "tokens.json").read_text())
    T = info["tokens"]
    ids = np.asarray(np.memmap(E65 / "tokens.raw", dtype=np.int64, mode="c"))  # copy-on-write: nothing is copied while the learner only reads
    kept = WORK / "bits.npy"
    bits = np.lib.format.open_memmap(kept, mode="r+" if kept.exists() else "w+", dtype=np.float32, shape=(T,))
    state = WORK / "state"
    if (state / "progress.json").exists() and not (state / "saving").exists():
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu = prog["done"], prog["cpu_seconds"]
    else:
        m = new_model(info)
        done, cpu = 0, 0.0
    for stop in sorted(set(list(range(SAVE_EVERY, T, SAVE_EVERY)) + [T])):
        if stop <= done:
            continue
        t0 = time.process_time()
        bits[done:stop] = m.read(ids, done, stop)
        cpu += time.process_time() - t0
        done = stop
        bits.flush()
        if stop < T:
            e68.save(m, state, done, cpu)
        print(json.dumps(dict(tokens_done=done, of=T, cpu_seconds=round(cpu), last_bits_per_token=float(bits[max(0, done - SAVE_EVERY) : done].mean()), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
    (WORK / "finished.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(m.start[-1]), cells_used=e68.cell_shares(m.cell)[0])) + "\n")
    e68.save(m, state, done, cpu)  # the learner that has read everything


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    import e65_view_mixer_at_scale as e65

    EVID.mkdir(parents=True, exist_ok=True)
    tk = json.loads((E65 / "tokens.json").read_text())
    d0, s0, T = tk["dev_start"], tk["slice_start"], tk["tokens"]
    base = np.load(E70 / "bits.npy", mmap_mode="r")
    new = np.load(WORK / "bits.npy", mmap_mode="r")
    base_fin, fin = json.loads((E70 / "finished.json").read_text()), json.loads((WORK / "finished.json").read_text())
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    dn = e65.network((E65 / "dev_text.txt").read_text(encoding="utf-8"), E65 / "dev_network.npz")
    join = lambda s, x, y: -np.log2(s * 2.0 ** (-x) + (1 - s) * 2.0 ** (-y))
    per = lambda n: e64.blocks(np.full(n, SLICE / n))

    def measures(tb):
        dm, bm = np.asarray(tb[d0:s0], np.float64), np.asarray(tb[s0:T], np.float64)
        table = {str(s): float(join(s, dm, dn).sum() / 262144) for s in SHARES}
        share = min(SHARES, key=lambda s: table[str(s)])
        joined = join(share, bm, bn)
        return dict(slice_bits_per_character=float(bm.sum() / SLICE), share_of_the_learner=share, development_join_by_share=table, joined_with_minimind_bits_per_character=float(joined.sum() / SLICE),
                    gain_over_minimind=float((bn.sum() - joined.sum()) / SLICE), gain_over_minimind_interval=e64.interval(e64.blocks(bn - joined), per(len(bn))),
                    stretch_bits_per_token=float(np.asarray(tb[d0 - STRETCH : d0], np.float64).mean())), bm, joined

    B, bm0, j0 = measures(base)
    N, bm1, j1 = measures(new)
    B.update(cpu_seconds=base_fin["cpu_seconds"], peak_gb=base_fin["peak_gb"])
    N.update(cpu_seconds=fin["cpu_seconds"], peak_gb=fin["peak_gb"], cells=fin["cells"], cells_used=fin["cells_used"])
    a = np.asarray(new[d0 - STRETCH : d0], np.float64) - np.asarray(base[d0 - STRETCH : d0], np.float64)
    net = float(bn.sum() / SLICE)
    res = dict(protocol="references/field_at_scale_protocol.md", tokens=T, minimind_bits_per_character=net, e70=B, e74=N,
               stretch_minus_e70=e64.interval(e64.blocks(a), e64.blocks(np.ones(len(a)))), slice_minus_e70=e64.interval(e64.blocks(bm1 - bm0), per(len(bm1))),
               joined_minus_e70_joined=e64.interval(e64.blocks(j1 - j0), per(len(j1))),
               by_block_of_2_26_tokens=[float(np.asarray(new[k : k + (1 << 26)], np.float64).mean() - np.asarray(base[k : k + (1 << 26)], np.float64).mean()) for k in range(0, T, 1 << 26)])
    res["predictions"] = dict(the_stretch=bool(res["stretch_minus_e70"]["mean"] <= -0.10 and res["stretch_minus_e70"]["hi"] < 0), the_slice=bool(N["slice_bits_per_character"] <= 2.92),
                              joined_with_minimind=bool(N["gain_over_minimind"] >= 0.175), not_yet_the_baseline=bool(N["slice_bits_per_character"] - net >= 0.25),
                              cost=bool(N["cpu_seconds"] <= 2.0 * B["cpu_seconds"] and N["peak_gb"] <= 11.0))
    p = res["predictions"]
    res["decisions"] = dict(the_learned_field_joins_the_librarys_settings_for_a_large_chinese_text=bool(p["the_stretch"] and p["the_slice"]))
    np.savez_compressed(EVID / "slice.npz", e74_per_token=bm1.astype(np.float32), e70_per_token=bm0.astype(np.float32), network_per_token=bn.astype(np.float32), e74_joined=j1.astype(np.float32))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run() if len(sys.argv) > 1 and sys.argv[1] == "run" else assemble()
