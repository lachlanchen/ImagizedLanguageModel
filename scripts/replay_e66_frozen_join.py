"""Give both released endpoint networks the same prequential memory."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e66_workstation"
PROTOCOL = ROOT / "references/e66_frozen_join_protocol.md"
DEST = ROOT / "references/evidence/e66_frozen_join.json"


def hash_file(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def last_row(arm):
    return json.loads((WORK / arm / "log.jsonl").read_bytes().splitlines()[-1])


def infer(path, row, cfg, ids):
    import torch
    from transformers import LlamaForCausalLM

    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["step"] != row["step"] or abs(state["trained_seconds"] - row["trained_seconds"]) > 0.051:
        raise ValueError("Endpoint checkpoint and log disagree")
    model = LlamaForCausalLM(cfg).to("cuda").eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    assert sum(p.numel() for p in model.parameters()) == 25829888
    out = []
    with torch.inference_mode():
        for i in range(0, len(ids) - 1, 512):
            x = torch.from_numpy(ids[i:i + 513]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(x[None,:-1]).logits[0].float()
            p = scores.log_softmax(-1)[torch.arange(len(x) - 1),x[1:]].exp()
            out.append(p.double().cpu().numpy())
    return np.maximum(np.concatenate(out), 1e-12)


def joined(p, m):
    half = len(p) // 2
    share = 0.5
    for _ in range(60):
        weighted = share * m[:half]
        share = float((weighted / (weighted + (1-share)*p[:half])).mean())
    return share, share*m[half:] + (1-share)*p[half:]


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if not all((WORK/arm/"complete").exists() for arm in ("plain","mixer")):
        raise RuntimeError("Both training arms must finish before endpoint replay")
    with (WORK / "owner.lock").open("a") as lock, TemporaryDirectory(dir=WORK) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = perf_counter()
        import torch
        from transformers import AutoTokenizer, LlamaConfig

        torch.set_num_threads(2)
        if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090 D":
            raise RuntimeError("Expected workstation 4090 D")
        audit = json.loads((ROOT/"references/evidence/e66_character_units.json").read_bytes())
        held = WORK/"heldout.txt"
        assert hash_file(held) == audit["source"]
        tok_path = (WORK/"tok").resolve()
        assert tok_path.name == audit["tokenizer_revision"]
        tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
        ids = np.asarray(tok(held.read_text(),add_special_tokens=False)["input_ids"], np.int64)
        assert len(ids) == audit["all_tokens"] and len(tok) == 6400
        ids = ids[:65536]
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=512, intermediate_size=1408,
                          num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2,
                          max_position_embeddings=1024, rms_norm_eps=1e-5, tie_word_embeddings=True,
                          bos_token_id=tok.bos_token_id or 1, eos_token_id=tok.eos_token_id or 2)
        memory_file = WORK / "mixer/memory_probabilities.npz"
        with np.load(memory_file,allow_pickle=False) as data:
            m = data["held"][1:].astype(np.float64)
        assert len(m) == len(ids)-1 and np.isfinite(m).all() and ((m>0) & (m<=1)).all()
        half = len(m)//2
        ratio = audit["all_chars_per_token"]
        arrays = dict(memory=m)
        score = {}
        drift = []
        for arm in ("plain","mixer"):
            path = WORK/arm/"checkpoint.pt"
            row = last_row(arm)
            p = infer(path,row,cfg,ids)
            share, j = joined(p,m)
            single = float(-np.log2(p[half:]).mean()/ratio)
            mix = float(-np.log2(j).mean()/ratio)
            drift.append(abs(single-row["bits_per_character"]["network_second_half"]))
            if arm=="mixer":
                drift.append(abs(mix-row["bits_per_character"]["joined"]))
            score[arm]=dict(step=row["step"], network=single, joined=mix, share=share,
                            training_seconds=row["trained_seconds"], checkpoint=hash_file(path))
            arrays[arm]=p
            arrays[arm+"_joined"]=j
        diff=(np.log2(arrays["plain_joined"])-np.log2(arrays["mixer_joined"]))/ratio
        gain=float(-diff.mean())  # plain loss minus jointly trained loss
        assert abs(gain-(score["plain"]["joined"]-score["mixer"]["joined"])) < 1e-9
        valid = max(drift) <= .0001
        path = Path(tmp)/"endpoint_probabilities.npz"
        np.savez_compressed(path, **arrays)
        private = WORK/"endpoint_probabilities.npz"
        if private.exists():
            if hash_file(private) != hash_file(path):
                raise FileExistsError(private)
        else:
            path.replace(private)
        result=dict(protocol=hash_file(PROTOCOL),source=hash_file(held),memory=hash_file(memory_file),
                    hardware=torch.cuda.get_device_name(),peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                    paired_targets=len(diff),chars=audit["spans"]["paired"]["character_count"][0],
                    arms=score, common_memory_seconds=last_row("mixer")["memory_seconds"],
                    gain_joint_training_bpc=gain,positive_means="lower joined loss from joint training",
                    block_gains_bpc=[float(-v.mean()) for v in np.array_split(diff,16)],
                    max_endpoint_drift=max(drift), replay_valid=valid,
                    clears_margin=bool(gain>=.02) if valid else None, margin=.02,
                    probabilities=hash_file(private),seconds=perf_counter()-start)
        staged=Path(tmp)/"receipt.json"
        staged.write_text(json.dumps(result,indent=2)+"\n")
        staged.replace(DEST)
        if not valid:
            raise ValueError("Endpoints did not reproduce within the registered tolerance")


if __name__ == "__main__":
    main()
