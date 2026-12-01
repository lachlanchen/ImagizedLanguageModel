"""E68 (references/memory_used_better_protocol.md): the token learner of E65 with its memory used better, over the
same 298.8 million tokens of MiniMind's pretraining text, once. Everything is as in E65's token pass (the signs are
MiniMind's tokens, their code and the views are those of E64 for Chinese, the stream is data/e65/tokens.raw) except
`compact=2` (an unbranched tail of a context's questions is kept in one cell; a sign met for the first time does not
take the place of a cell that has counted more than once) and the layout of the tables (four times the cells for the
views of the last 2 to 5 tokens, a fourth for every view that joins a mark with the last tokens). Arms:

    full    E65's memory (5.3 GB of tables)
    half    half of it (2.7 GB)

    python3 -W ignore scripts/e68_memory_used_better.py half|full   one arm; resumes from data/e68/<arm>_state
    python3 -W ignore scripts/e68_memory_used_better.py             assemble references/evidence/e68_memory_used_better/result.json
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

M, E65, WORK = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e68"
EVID = ROOT / "references/evidence/e68_memory_used_better"
ARMS = dict(full=dict(bits=24), half=dict(bits=23))
SAVE_EVERY, SLICE, STRETCH, SHARES = 1 << 26, 262145, 1 << 25, (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def save(m, folder, done, cpu):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "saving").write_text("")
    m.save(folder)
    (folder / "progress.json").write_text(json.dumps(dict(done=int(done), cpu_seconds=cpu)) + "\n")
    (folder / "saving").unlink()


def cell_shares(cell, step=1 << 26):
    """The share of cells in use and of cells that keep one follower, counted a piece at a time (the whole table at once would need several times its memory)."""
    used = one = 0
    for a in range(0, len(cell), step):
        c = np.asarray(cell[a : a + step])
        used += int(np.count_nonzero(c))
        one += int(np.count_nonzero(c >> np.uint32(31)))
    return used / len(cell), one / len(cell)


def layout(table):
    """Four times the cells for the views of the last 2 to 5 tokens; a fourth for every view that joins a mark (a content token met earlier, the passage, the stretch) with the last tokens."""
    order = (table["offs"] > 0).sum(1)
    with_mark = (table["auxc"] < 0).any(1) & (order > 0)
    return [2 if (table["chain"][i] == 1 and order[i] >= 2) else (-2 if with_mark[i] else 0) for i in range(len(order))]


def run(arm):
    WORK.mkdir(parents=True, exist_ok=True)
    info = json.loads((E65 / "tokens.json").read_text())
    T = info["tokens"]
    ids = np.asarray(np.memmap(E65 / "tokens.raw", dtype=np.int64, mode="r+"))
    kept = WORK / f"{arm}_bits.npy"
    bits = np.lib.format.open_memmap(kept, mode="r+" if kept.exists() else "w+", dtype=np.float32, shape=(T,))
    state = WORK / f"{arm}_state"
    if (state / "progress.json").exists() and not (state / "saving").exists():
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu = prog["done"], prog["cpu_seconds"]
    else:
        first = np.load(M / "train_tokens.npy").astype(np.int64)  # the tokens of the first 8,388,606 characters, as in E65
        counts = np.bincount(first, minlength=info["signs"])
        S = e64.CHINESE
        table = mixer.views(**S["views"])
        m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, info["signs"])), table, content=mixer.content_signs(counts), page_sign=info["line_end_token"],
                        compact=2, more_bits=layout(table), **dict(S["model"], **ARMS[arm]))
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
            save(m, state, done, cpu)
        print(json.dumps(dict(arm=arm, tokens_done=done, of=T, cpu_seconds=round(cpu), last_bits_per_token=float(bits[max(0, done - SAVE_EVERY) : done].mean()), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
    used, one = cell_shares(m.cell)
    (WORK / f"{arm}_finished.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(len(m.cell)), cells_used=used,
                                                               cells_keeping_one_follower=one)) + "\n")
    save(m, state, done, cpu)  # the learner that has read everything: it can go on reading, or write


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    import e65_view_mixer_at_scale as e65

    EVID.mkdir(parents=True, exist_ok=True)
    tk = json.loads((E65 / "tokens.json").read_text())
    d0, s0, T = tk["dev_start"], tk["slice_start"], tk["tokens"]
    base = np.load(E65 / "token_bits.npy", mmap_mode="r")
    base_fin = json.loads((E65 / "token_finished.json").read_text())
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    dn = e65.network((E65 / "dev_text.txt").read_text(encoding="utf-8"), E65 / "dev_network.npz")
    join = lambda s, x, y: -np.log2(s * 2.0 ** (-x) + (1 - s) * 2.0 ** (-y))
    chars_per_token = SLICE / (T - s0)

    def measures(tb):
        dm, bm = np.asarray(tb[d0:s0], np.float64), np.asarray(tb[s0:T], np.float64)
        table = {str(s): float(join(s, dm, dn).sum() / 262144) for s in SHARES}
        share = min(SHARES, key=lambda s: table[str(s)])
        joined = join(share, bm, bn)
        return dict(stretch_bits_per_token=float(np.asarray(tb[d0 - STRETCH : d0], np.float64).mean()), whole_pass_bits_per_token=float(np.asarray(tb[:d0], np.float64).mean()),
                    slice_bits_per_character=float(bm.sum() / SLICE), share_of_the_learner=share, joined_with_minimind_bits_per_character=float(joined.sum() / SLICE),
                    gain_over_minimind=float((bn.sum() - joined.sum()) / SLICE)), bm, joined

    res = dict(protocol="references/memory_used_better_protocol.md", tokens=T, stretch=dict(first=int(d0 - STRETCH), tokens=STRETCH), minimind_bits_per_character=float(bn.sum() / SLICE), arms={})
    res["arms"]["e65"], bm0, j0 = measures(base)
    res["arms"]["e65"].update(cpu_seconds=base_fin["cpu_seconds"], peak_gb=base_fin["peak_gb"])
    keep = dict(e65_per_token=bm0.astype(np.float32), network_per_token=bn.astype(np.float32))
    for arm in ARMS:
        if not (WORK / f"{arm}_finished.json").exists():
            continue
        tb = np.load(WORK / f"{arm}_bits.npy", mmap_mode="r")
        r, bm, joined = measures(tb)
        fin = json.loads((WORK / f"{arm}_finished.json").read_text())
        a = np.asarray(tb[d0 - STRETCH : d0], np.float64) - np.asarray(base[d0 - STRETCH : d0], np.float64)
        r.update(cpu_seconds=fin["cpu_seconds"], peak_gb=fin["peak_gb"], cells=fin["cells"], cells_used=fin["cells_used"], cells_keeping_one_follower=fin["cells_keeping_one_follower"],
                 stretch_minus_e65=e64.interval(e64.blocks(a), e64.blocks(np.ones(len(a)))),
                 slice_minus_e65=e64.interval(e64.blocks(bm - bm0), e64.blocks(np.full(len(bm), SLICE / len(bm)))),
                 joined_minus_minimind=e64.interval(e64.blocks(joined - bn), e64.blocks(np.full(len(bn), SLICE / len(bn)))),
                 by_block_of_2_25_tokens=[float(np.asarray(tb[k : k + STRETCH], np.float64).mean() - np.asarray(base[k : k + STRETCH], np.float64).mean()) for k in range(0, d0 - STRETCH + 1, STRETCH)])
        res["arms"][arm] = r
        keep[f"{arm}_per_token"] = bm.astype(np.float32)
    A, B = res["arms"], res["arms"]["e65"]
    if "full" in A and "half" in A:
        F, H = A["full"], A["half"]
        res["predictions"] = dict(the_same_memory_used_better=bool(F["stretch_minus_e65"]["mean"] <= -0.15 and F["stretch_minus_e65"]["hi"] < 0),
                                  half_the_memory_is_enough=bool(H["stretch_minus_e65"]["mean"] <= 0.0),
                                  the_slice=bool(F["slice_bits_per_character"] <= B["slice_bits_per_character"] - 0.08),
                                  closer_to_the_baseline=bool(F["gain_over_minimind"] >= B["gain_over_minimind"] + 0.02),
                                  cost=bool(F["cpu_seconds"] <= 1.1 * B["cpu_seconds"] and F["peak_gb"] <= 8.0 and H["peak_gb"] <= 5.5))
        p = res["predictions"]
        res["decisions"] = dict(these_become_the_librarys_settings_for_a_large_text=bool(p["the_same_memory_used_better"] and p["the_slice"]))
    np.savez_compressed(EVID / "slice.npz", **keep)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
