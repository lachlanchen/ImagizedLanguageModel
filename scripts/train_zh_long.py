"""E11b (references/zh_long_transformer_protocol.md): the E4 table transformer for
10 passes with cosine decay, evaluated after every pass. Compute is counted in
updates (0.2785 s per update, T's measured rate); the process's CPU-seconds of
training are also recorded per pass (addendum to the protocol).

The run checkpoints after every pass and resumes from the last finished pass,
so a machine restart loses at most one pass. Each pass's window order depends
only on its own seed, so a resumed run is identical to an uninterrupted one.
Writes references/evidence/e11b_zh/T_long.json and models/e4_zh/T_long/.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_zh_glyph import BATCH, CTX, LR, SEED, THREADS, WARMUP, build, evaluate, load, summarize  # noqa: E402

EVID = ROOT / "references/evidence/e11b_zh"
MODELS = ROOT / "models/e4_zh/T_long"
CKPT = ROOT / "data/zh_glyph/T_long_ckpt.pt"
PASSES, SEC_PER_UPDATE, KN_SECONDS = 10, 1140.7 / 4096, 12.0
LEVELS = {"kn_alone": 6.078, "kn_plus_T": 5.988}


def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / "T_long.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    model, row = build("T", meta, d)
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    per_pass = n_win // BATCH
    total = PASSES * per_pass
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, passes, step, start_pass, resumes = [], [], 0, 0, 0
    if CKPT.exists():
        ck = torch.load(CKPT, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        log, passes, step, start_pass, resumes = ck["log"], ck["passes"], ck["step"], ck["pass"], ck["resumes"] + 1
        print(json.dumps({"resumed_after_pass": start_pass, "step": step}), flush=True)
    # the machine restarts about once an hour, which is shorter than a pass under load:
    # the exact state is also kept every 256 updates inside a pass
    mid, first_b, wall_done, cpu_done = CKPT.with_name("T_long_mid.pt"), 0, 0.0, 0.0
    if mid.exists():
        mk = torch.load(mid, weights_only=False)
        if mk["pass"] == start_pass:
            model.load_state_dict(mk["model"])
            opt.load_state_dict(mk["opt"])
            torch.set_rng_state(mk["rng"])
            log, step, first_b, wall_done, cpu_done, resumes = mk["log"], mk["step"], mk["b"], mk["wall"], mk["cpu"], resumes + 1
            print(json.dumps({"resumed_inside_pass": start_pass + 1, "step": step}), flush=True)
    for p in range(start_pass, PASSES):
        order = np.random.default_rng(SEED + p).permutation(n_win)
        t0, c0 = time.time() - wall_done, time.process_time() - cpu_done
        for b in range(first_b, per_pass):
            if b % 256 == 0 and b > first_b:
                tmp = mid.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), log=log, step=step, b=b,
                                wall=time.time() - t0, cpu=time.process_time() - c0, **{"pass": p}), tmp)
                tmp.replace(mid)
            step += 1
            warm = min(1.0, step / WARMUP)
            cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g in opt.param_groups:
                g["lr"] = LR * warm * cos
            idx = order[b * BATCH : (b + 1) * BATCH]
            w = torch.stack([train[k * CTX : k * CTX + CTX + 1] for k in idx])
            logits = model(row[w[:, :-1]])
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), row[w[:, 1:]].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 200 == 0:
                log.append(dict(step=step, loss_bits=loss.item() / math.log(2)))
                print(json.dumps(log[-1]), flush=True)
        train_wall, train_cpu = time.time() - t0, time.process_time() - c0
        first_b, wall_done, cpu_done = 0, 0.0, 0.0
        bits, rbits = evaluate(model, row, d, "T")
        s = summarize(bits, rbits, d)
        passes.append(dict(passes=p + 1, updates=step, compute_seconds=round(step * SEC_PER_UPDATE, 1),
                           train_wall_seconds=round(train_wall, 1), train_cpu_seconds=round(train_cpu, 1), **s))
        print(json.dumps({"pass": p + 1, "all_bpc": s["all"], "train_cpu_seconds": round(train_cpu, 1)}), flush=True)
        np.savez_compressed(EVID / f"pass{p + 1}_targets.npz", bits=bits.astype(np.float32), rbits=rbits.astype(np.float32))
        tmp = CKPT.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), log=log, passes=passes, step=step, resumes=resumes, **{"pass": p + 1}), tmp)
        tmp.replace(CKPT)
        # progress after every pass, so the frontier can be read before the run ends
        (EVID / "T_long_partial.json").write_text(json.dumps(dict(
            passes=passes, total_updates=total, resumes=resumes,
            cumulative_train_cpu_seconds=[round(float(x), 1) for x in np.cumsum([q["train_cpu_seconds"] for q in passes])]), indent=1) + "\n")
    reached = {}
    for k, lvl in LEVELS.items():
        hit = [q for q in passes if q["all"] <= lvl]
        if hit:
            q = hit[0]
            reached[k] = dict(level=lvl, passes=q["passes"], updates=q["updates"],
                              multiplier=q["updates"] * SEC_PER_UPDATE / KN_SECONDS)
        else:
            reached[k] = dict(level=lvl, passes=None, text=f"> {total * SEC_PER_UPDATE / KN_SECONDS:.0f}x")
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("causal", "row", "unseen"))},
              MODELS / "weights.safetensors")
    res = dict(protocol="references/zh_long_transformer_protocol.md", passes=passes, reached=reached,
               sec_per_update=SEC_PER_UPDATE, kn_seconds=KN_SECONDS, total_updates=total, resumes=resumes,
               cumulative_train_cpu_seconds=[round(float(x), 1) for x in np.cumsum([q["train_cpu_seconds"] for q in passes])],
               log=log)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(reached, indent=1))


if __name__ == "__main__":
    main()
