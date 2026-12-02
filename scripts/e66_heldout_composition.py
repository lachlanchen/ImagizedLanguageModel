"""What the held-out text of E66 is, rebuilt from the public file (no model is run).

E66 (references/training_beside_the_mixer_protocol.md) holds out the last 2,000,000 characters of MiniMind's
`pretrain_t2t_mini.jsonl` and trains on the first 50,000,000 tokens. This script fetches the end of that file from
Hugging Face by byte range, rebuilds the held-out text exactly as the protocol's step 1 does, checks its SHA-256
against the workstation's, tokenises it with MiniMind's tokenizer, and measures how much of it and of samples across
the file is written in Chinese characters. It then finds the byte at which the file turns from Chinese to English.

    python3 scripts/e66_heldout_composition.py

Writes references/evidence/e66_training_beside_the_mixer/heldout_composition.json. Needs the network and the
tokenizer in data/minimind/MiniMind2-Small (the same revision as the workstation's).
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/e66_training_beside_the_mixer/heldout_composition.json"
URL = "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl"
SIZE, FILE_SHA = 1241043656, "6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c"
WORKSTATION_HELD_SHA = "9c2e8e10b85c78625e08bbb0e986a474452743b66d7331e29d2b5296df3639ce"
chinese = lambda s: len(re.findall(r"[一-鿿]", s)) / max(len(s), 1)
latin = lambda s: len(re.findall(r"[A-Za-z]", s)) / max(len(s), 1)


def fetch(first, last):
    return subprocess.run(["curl", "-s", "-L", "-m", "180", "-r", f"{first}-{last}", URL], capture_output=True, check=True).stdout


def texts(raw, whole_last=False):
    lines = raw.split(b"\n")[1:] if whole_last else raw.split(b"\n")[1:-1]  # the first line of a range is cut; so is the last unless the range ends the file
    return [json.loads(l)["text"] for l in lines if l.strip()]


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "data/minimind/MiniMind2-Small")
    held = "\n".join(texts(fetch(SIZE - 10_000_000, SIZE - 1), whole_last=True))[-2_000_000:]
    sha = hashlib.sha256(held.encode()).hexdigest()
    ids = tok(held, add_special_tokens=False, verbose=False)["input_ids"]
    scored = tok.decode(ids[:65536])
    res = dict(file=dict(name="pretrain_t2t_mini.jsonl", bytes=SIZE, sha256_on_hugging_face=FILE_SHA),
               held_out=dict(characters=len(held), sha256=sha, same_as_the_workstations=sha == WORKSTATION_HELD_SHA, tokens=len(ids), characters_per_token=round(len(held) / len(ids), 4),
                             share_of_chinese_characters=round(chinese(held), 4), share_of_latin_letters=round(latin(held), 4),
                             scored_first_65536_tokens=dict(characters=len(scored), share_of_chinese_characters=round(chinese(scored), 4), share_of_latin_letters=round(latin(scored), 4)),
                             begins=held[:160]),
               along_the_file=[])
    for f in (0.0, 0.05, 0.1, 0.13, 0.25, 0.5, 0.8, 0.9, 0.95, 0.96, 0.98, 0.995):
        at = int(SIZE * f)
        body = "\n".join(texts(fetch(at, at + 199_999)))
        n = len(tok(body, add_special_tokens=False, verbose=False)["input_ids"])
        res["along_the_file"].append(dict(at_byte=at, share_of_the_file=f, characters=len(body), share_of_chinese_characters=round(chinese(body), 3), share_of_latin_letters=round(latin(body), 3), characters_per_token=round(len(body) / n, 2)))
    lo, hi = int(SIZE * 0.95), int(SIZE * 0.98)
    for _ in range(14):
        mid = (lo + hi) // 2
        if chinese("".join(texts(fetch(mid, mid + 199_999)))) > 0.2:
            lo = mid
        else:
            hi = mid
    res["turns_to_english"] = dict(between_bytes=[lo, hi], english_bytes_at_the_end=SIZE - hi, share_of_the_file=round((SIZE - hi) / SIZE, 4))
    res["reading"] = ("The registered training text of E66 (the first 50,000,000 tokens, about the first 13% of the file) is Chinese; the held-out text (the last 2,000,000 characters) "
                      "lies wholly in the English block that ends the file. The comparison is of a network trained on Chinese and scored on English against a learner that goes on learning while it reads the English.")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "along_the_file"}, ensure_ascii=False, indent=1)[:1800])
    for r in res["along_the_file"]:
        print(r)


if __name__ == "__main__":
    main()
