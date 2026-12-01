"""E63 (references/four_characters_per_position_protocol.md): read four characters per position. Windows of 68
characters: 16 input patches from characters 0..63, targets characters 4..67. Test windows end where G's do, so
every model scores the same targets (G's windows 1..4095). Checkpoints every 200 updates and resumes.
Writes references/evidence/e12_zh/chunk4.json and models/e4_zh/C4/.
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
from ilm.visual_lm.zh_glyph import CTX, ChunkBodyK  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402
from train_zh_glyph import BATCH, LR, SEED, STEPS, THREADS, WARMUP, load  # noqa: E402

K = 4
EVID = ROOT / "references/evidence/e12_zh"
MODELS = ROOT / "models/e4_zh/C4"
CKPT = ROOT / "data/zh_glyph/C4_ckpt.pt"
LN2 = math.log(2)


def windows(stream, starts):
    return torch.stack([stream[s - K + 1 : s + CTX + 1] for s in starts])  # 68 characters: s-3 .. s+64


def step_logits(model, w):
    patches = w[:, :CTX].reshape(w.shape[0], CTX // K, K)
    tgt = w[:, K:].reshape(w.shape[0], CTX // K, K)
    return model(patches, tgt), tgt


@torch.no_grad()
def evaluate(model, d):
    model.eval()
    test = torch.from_numpy(d["test"].astype(np.int64))
    n_win = (len(test) - 1) // CTX
    starts = [k * CTX for k in range(1, n_win)]
    out = []
    for b in range(0, len(starts), BATCH):
        w = windows(test, starts[b : b + BATCH])
        logits, tgt = step_logits(model, w)
        lq = [torch.log_softmax(l, -1).gather(-1, tgt[..., i : i + 1]).squeeze(-1) for i, l in enumerate(logits)]
        out.append(torch.stack(lq, -1).reshape(w.shape[0], -1))
    model.train()
    return (torch.cat(out).reshape(-1).numpy() / -LN2).astype(np.float64)


def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / "chunk4.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    model = ChunkBodyK(d["glyphs"], K)
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    starts_all = [k * CTX for k in range(1, n_win)]
    order = np.random.default_rng(SEED).permutation(len(starts_all))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, first, done_seconds, cpu_done, resumes = [], 1, 0.0, 0.0, 0
    if CKPT.exists():
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        log, first, done_seconds, cpu_done, resumes = ck["log"], ck["step"] + 1, ck["seconds"], ck["cpu_seconds"], ck["resumes"] + 1
    t0, c0 = time.time(), time.process_time()
    for step in range(first, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        idx = order[((step - 1) * BATCH) % len(order) : ((step - 1) * BATCH) % len(order) + BATCH]
        w = windows(train, [starts_all[i] for i in idx])
        logits, tgt = step_logits(model, w)
        n = logits[0].shape[-1]
        loss = sum(torch.nn.functional.cross_entropy(l.reshape(-1, n), tgt[..., i].reshape(-1)) for i, l in enumerate(logits)) / K
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            log.append(dict(step=step, loss_bits=loss.item() / LN2, seconds=round(done_seconds + time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
        if step % 200 == 0:
            tmp = CKPT.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), log=log, step=step, seconds=done_seconds + time.time() - t0, cpu_seconds=cpu_done + time.process_time() - c0, resumes=resumes), tmp)
            tmp.replace(CKPT)
    train_seconds, cpu_seconds = done_seconds + time.time() - t0, cpu_done + time.process_time() - c0
    bits = evaluate(model, d)
    g = np.load(ROOT / "references/evidence/e4_zh/G_final_targets.npz")["bits"].astype(np.float64)[CTX:]
    c2 = np.load(EVID / "chunk_final_targets.npz")["bits"].astype(np.float64)
    y = d["test"][1:][CTX:]
    art = d["test_article"][1:][CTX:]
    cnt = d["counts"][y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    np.savez_compressed(EVID / "chunk4_final_targets.npz", bits=bits.astype(np.float32))
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("img", "causal"))}, MODELS / "weights.safetensors")
    by_place = {str(i + 1): float(bits.reshape(-1, K)[:, i].mean()) for i in range(K)}
    two = json.loads((EVID / "chunk.json").read_text())
    res = dict(protocol="references/four_characters_per_position_protocol.md", steps=STEPS, train_seconds=round(train_seconds, 1), train_cpu_seconds=round(cpu_seconds, 1), resumes=resumes,
               seconds_per_update=train_seconds / STEPS, two_character_seconds_per_update=two["train_seconds"] / two["steps"], parameters=sum(p.numel() for p in model.parameters()), body_positions_per_character=1 / K,
               bpc={k: float(bits[m].mean()) for k, m in masks.items()}, bpc_G_same_targets={k: float(g[m].mean()) for k, m in masks.items()}, bpc_two_characters_same_targets={k: float(c2[m].mean()) for k, m in masks.items()},
               bpc_by_place_in_the_patch=by_place, four_minus_G={k: boot(bits - g, art, m) for k, m in masks.items()}, four_minus_two={k: boot(bits - c2, art, m) for k, m in masks.items()}, log=log)
    a = res["bpc"]["all"]
    res["predictions"] = dict(quality_nearly_kept=bool(a <= res["bpc_G_same_targets"]["all"] + 0.3), worse_than_two_characters=bool(a > res["bpc_two_characters_same_targets"]["all"]),
                              cheaper_to_train=bool(res["seconds_per_update"] < res["two_character_seconds_per_update"]))
    res["decisions"] = dict(a_quarter_of_the_positions_at_nearly_matched_quality=res["predictions"]["quality_nearly_kept"])
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    CKPT.unlink(missing_ok=True)
    print(json.dumps({k: res[k] for k in ("bpc", "bpc_by_place_in_the_patch", "predictions", "decisions", "train_seconds")}))


if __name__ == "__main__":
    main()
