"""Development (not a registered test): marks of sentence structure for the view mixer with characters as signs,
found by the learner (`ilm.structure.find_trackers`) and given by hand, on the development texts of E64.
    python3 scripts/dev_structure_chars.py en|zh|mm <training characters, 0 for all> [bits] [classes kept] [depth of a kind]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer, structure  # noqa: E402
import dev_view_mixer as dev  # noqa: E402
import e64_view_mixer as e64  # noqa: E402


def main():
    what, n_train = sys.argv[1], int(sys.argv[2])
    bits = int(sys.argv[3]) if len(sys.argv) > 3 else 22
    keep = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    kind_depth = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    tr, he, vocab = dict(en=dev.english, mm=dev.minimind, zh=dev.wikipedia)[what](n_train)
    if what == "zh":
        vocab = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
    n = len(vocab)
    S = e64.ENGLISH if what == "en" else e64.CHINESE
    counts = np.bincount(tr, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    ids = np.concatenate([tr, he])
    t0 = time.process_time()
    found = structure.find_trackers(tr[: 1 << 20], tree, counts, keep=keep, kind_depth=kind_depth)
    print(f"{found['candidates']} classes scored by counting in {time.process_time() - t0:.0f} CPU-seconds", flush=True)
    for key in ("since", "after"):
        for c in found[key]:
            top = sorted(c["members"], key=lambda i: -counts[i])[:12]
            print(f"  {key:<5} saves {c['saved']:.3f} bits  depth {c['depth']}  {100 * c['share']:.1f}% of the text  {len(c['members'])} signs  e.g. " + " ".join(repr(vocab[i]) for i in top), flush=True)
    arms = dict(base=(None, []), found=structure.tracker_marks(ids, found, n), hand=structure.hand_marks(ids, vocab, end=structure.END + ("." if what == "en" else "")))
    model = dict(S["model"], bits=bits)
    for name, (aux, extra) in arms.items():
        table = mixer.views(**S["views"], aux=extra)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, letter=mixer.letters_of(vocab) if what == "en" else None, content=mixer.content_signs(counts) if "recent" in S["views"] else None, page_sign=vocab.index("\n"), **model)
        got = m.read(ids, aux=aux)[len(tr):]
        del m
        print(json.dumps(dict(text=what, set=name, views=int(len(table["chain"])), bits_per_character=float(got.mean()), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
