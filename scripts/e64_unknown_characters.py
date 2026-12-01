"""E64, a correction found after the test was registered and before its result was read as final.

In the English and MiniMind texts the learner's signs are the characters of the training text. A test
character that the training text never showed is the one sign "<new>", so the learner's bits for it are
the bits for "some unknown character" and do not say which. A complete code must also name the character.
This script charges each such character log2(1,114,112) = 20.09 bits, the cost of naming it among all
code points, and recomputes the test's numbers and predictions with the charge. Chinese Wikipedia needs
none: there every character of the inventory is a sign. The reference compressor and MiniMind code every
character and need none.

The join with MiniMind (prediction 10) is judged here by the valid join of scripts/e64_token_join.py, not by
the registered computation, which is not a model.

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
    T, U = res["texts"], out["texts"]
    main_ = dict(en=U["en"]["arms_with_the_charge"]["main"], zh=T["zh"]["arms"]["main"]["bits_per_character"], mm=U["mm"]["arms_with_the_charge"]["main"])
    below = lambda k: bool(main_[k] <= e64.COUNT_SYSTEM[k] - 0.15 and main_[k] < T[k]["reference"])
    net = T["mm"]["network"]["network_bits_per_character"]
    valid = json.loads((e64.EVID / "token_level_join.json").read_text())["test"]["registered_share"]  # the join done validly (scripts/e64_token_join.py)
    changed = dict(english=below("en"), chinese_wikipedia=below("zh"), minimind_text=below("mm"), not_the_baselines_quality=bool(main_["mm"] - net >= 1.0),
                   adds_to_the_baseline_on_its_own_text=bool(-valid["joined_minus_network"]["mean"] >= 0.10))
    out["join_with_the_network"] = dict(as_registered_not_a_model=T["mm"]["network"]["joined_bits_per_character"], valid=valid["joined_bits_per_character"], network=net, valid_gain=-valid["joined_minus_network"]["mean"])
    out["main_with_the_charge"] = main_
    out["predictions_corrected"] = {**res["predictions"], **changed}
    out["predictions_that_change"] = [k for k, v in changed.items() if res["predictions"][k] != v]
    (e64.EVID / "unknown_characters.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
