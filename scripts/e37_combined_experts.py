"""E37 (references/combined_experts_protocol.md): the page-image tilt of E34 and the
copy memory of E31 in one system, at 2^23 training characters.

Writes references/evidence/e37_combined_experts/result.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e31_suffix_memory as e31  # noqa: E402
from ilm.suffix_memory import SuffixMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, E34C = ROOT / "references/evidence/e37_combined_experts", ROOT / "data/e34"
PICK, Q = ("real300", 2.0), 23


def feats(stream, kn):
    cache, ind, klen = e14.cache_induction(e14.windows(stream))
    return dict(kn=kn, cache=cache, ind=ind, klen=klen)


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("dev", "test"))
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    e34 = json.loads((ROOT / "references/evidence/e34_page_image/result.json").read_text())["sizes"][str(Q)]
    assert (e34["real"]["table"], e34["real"]["lam"]) == PICK
    zd, zt = np.load(E34C / f"dev_{Q}.npz", allow_pickle=True), np.load(E34C / f"test_{Q}.npz", allow_pickle=True)
    fd, ft = feats(dev, zd["tilt"].item()[PICK]), feats(test, zt["tilt"].item()[PICK])
    plain_d, plain_t = feats(dev, zd["kn"]), feats(test, zt["kn"])
    base = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    copy_only = np.load(ROOT / "references/evidence/e31_suffix_memory/targets_2p23.npz")["suffix_memory"].astype(np.float64)
    tilt_only = np.load(ROOT / "references/evidence/e34_page_image/targets_2p23.npz")["page_image"].astype(np.float64)
    # the pieces reproduce the frozen single systems
    chk = e14.apply(plain_t, e14.fit(plain_d, n_omega), n_omega)
    assert abs(chk.mean() - base.mean()) < 1e-4, (chk.mean(), base.mean())
    best = e14.fit(fd, n_omega)
    chk = e14.apply(ft, best, n_omega)
    assert abs(chk.mean() - tilt_only.mean()) < 1e-4, (chk.mean(), tilt_only.mean())
    c0 = time.process_time()
    mem = SuffixMemory(np.load(Z / "train.npy")[: 2 ** Q + 1].astype(np.int32), depth=e31.MAX_LEN + 2)
    ed, cd, _ = e31.expert(mem, *e31.contexts(dev))
    et, ct, lt = e31.expert(mem, *e31.contexts(test))
    del mem
    par = dict(eps=best["eps"], rho=best["rho"])
    new = e31.fit_apply(fd, ft, par, n_omega, ed, cd, et, ct)
    n = len(new)
    ones, ctf = np.ones(n, bool), ct.reshape(-1)
    W = e14.windows(test)
    seen = np.stack([(W[:, :j] == W[:, j : j + 1]).any(1) for j in range(1, e14.CTX + 1)], 1).reshape(-1)
    single = dict(e14=base, copy_memory=copy_only, page_image=tilt_only)
    res = dict(protocol="references/combined_experts_protocol.md", training_characters=2 ** Q, tilt=dict(table=PICK[0], lam=PICK[1]), eps=par["eps"], rho=par["rho"],
               bits=dict(combined=float(new.mean()), **{k: float(v.mean()) for k, v in single.items()}),
               paired={f"combined_minus_{k}": boot(new - v[:n], art[:n], ones) for k, v in single.items()},
               by_corpus_match={e31.NAMES[c]: dict(share=float((ctf == c).mean()), **{k: float(v[:n][ctf == c].mean()) for k, v in single.items()}, combined=float(new[ctf == c].mean()))
                                for c in range(len(e31.NAMES)) if (ctf == c).any()},
               by_target={name: dict(share=float(m.mean()), **{k: float(v[:n][m].mean()) for k, v in single.items()}, combined=float(new[m].mean())) for name, m in (("already_on_page", seen), ("new_on_page", ~seen))},
               cpu_seconds=round(time.process_time() - c0, 1))
    gain = res["bits"]["e14"] - res["bits"]["combined"]
    sum_single = (res["bits"]["e14"] - res["bits"]["copy_memory"]) + (res["bits"]["e14"] - res["bits"]["page_image"])
    beats_both = bool(res["paired"]["combined_minus_copy_memory"]["hi"] < 0 and res["paired"]["combined_minus_page_image"]["hi"] < 0)
    res["gain"] = dict(combined=gain, sum_of_single_gains=sum_single, share_of_sum=gain / sum_single)
    res["decision"] = dict(gains_add=bool(gain >= 0.173), add_in_part=bool(beats_both and gain < 0.173), overlap=bool(not beats_both))
    np.savez_compressed(EVID / "targets.npz", combined=new.astype(np.float32), match_length=lt.astype(np.int8), new_on_page=~seen)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("by_corpus_match",)}))


if __name__ == "__main__":
    main()
