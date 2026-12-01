"""E64, a correction found after the test was registered and before its result was read as final.

In the English and MiniMind texts the learner's signs are the characters of the training text. A test
character that the training text never showed is the one sign "<new>", so the learner's bits for it are
the bits for "some unknown character" and do not say which. A complete code must also name the character.
This script charges each such character log2(1,114,112) = 20.09 bits, the cost of naming it among all
code points, and recomputes the test's numbers and predictions with the charge. Chinese Wikipedia needs
none: there every character of the inventory is a sign. The reference compressor and MiniMind code every
character and need none.

Reads the frozen files of E64; writes references/evidence/e64_view_mixer/unknown_characters.json.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e64_view_mixer as e64  # noqa: E402

CHARGE = math.log2(1114112)


def main():
    res = json.loads((e64.EVID / "result.json").read_text())
    out = dict(charge_bits=CHARGE, texts={})
    for key in ("en", "mm"):
        D = e64.TEXTS[key]()
        unknown = D["test"] == 0
        extra = CHARGE * unknown.sum() / len(D["test"])
        arms = {a: v["bits_per_character"] + extra for a, v in res["texts"][key]["arms"].items()}
        out["texts"][key] = dict(unknown_characters=int(unknown.sum()), distinct=int(len(set(c for c, u in zip(D["text"][1], unknown) if u))), characters=int(len(D["test"])),
                                 added_bits_per_character=float(extra), arms_with_the_charge=arms)
        if key == "mm":
            z = np.load(e64.WORK / "mm_tokens.npz")
            off = np.load(e64.WORK / "mm_network.npz")["off"]
            owner = np.full(len(D["test"]), -1, np.int64)
            for k, (a, b) in enumerate(off):
                owner[a:b] = k
            for i in range(len(owner) - 2, -1, -1):
                if owner[i] < 0:
                    owner[i] = owner[i + 1]
            owner[owner < 0] = len(off) - 1
            bm = z["learner"] + CHARGE * np.bincount(owner, weights=unknown.astype(np.float64), minlength=len(off))
            bn, chars = z["network"], z["characters"]
            share = res["texts"]["mm"]["network"]["share_of_the_learner"]
            joined = -np.log2(share * 2.0 ** (-bm) + (1 - share) * 2.0 ** (-bn))
            total = float(chars.sum())
            out["texts"][key]["network"] = dict(network_bits_per_character=float(bn.sum() / total), learner_bits_per_character=float(bm.sum() / total), joined_bits_per_character=float(joined.sum() / total),
                                                joined_minus_network=e64.interval(e64.blocks(joined - bn), e64.blocks(chars)))
    T, U = res["texts"], out["texts"]
    main_ = dict(en=U["en"]["arms_with_the_charge"]["main"], zh=T["zh"]["arms"]["main"]["bits_per_character"], mm=U["mm"]["arms_with_the_charge"]["main"])
    below = lambda k: bool(main_[k] <= e64.COUNT_SYSTEM[k] - 0.15 and main_[k] < T[k]["reference"])
    net = U["mm"]["network"]
    changed = dict(english=below("en"), chinese_wikipedia=below("zh"), minimind_text=below("mm"), not_the_baselines_quality=bool(main_["mm"] - net["network_bits_per_character"] >= 1.0),
                   adds_to_the_baseline_on_its_own_text=bool(net["joined_bits_per_character"] <= net["network_bits_per_character"] - 0.10))
    out["main_with_the_charge"] = main_
    out["predictions_with_the_charge"] = {**res["predictions"], **changed}
    out["predictions_that_change"] = [k for k, v in changed.items() if res["predictions"][k] != v]
    (e64.EVID / "unknown_characters.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
