"""Assemble publication/ilm-theory/visual/mixer.json and the interactive page mixer.html (mixer_template.html with the data inside), from frozen evidence only:
E64 (the view mixer on three texts; the token-by-token comparison with MiniMind on a slice of MiniMind's text),
E67 (marks of sentence structure), E65 (the mixer over the whole of MiniMind's text) when it exists, and the development probe of
how far back MiniMind's lead reaches.
The passages shown are the first six of the slice with at least 200 characters; up to 360 characters of each.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "references/evidence"
OUT = ROOT / "publication/ilm-theory/visual/mixer.json"
PASSAGES, MIN_LEN, SHOWN = 6, 200, 360


def read(p):
    p = EV / p
    return json.loads(p.read_text()) if p.exists() else None


def main():
    e64, fix, join, ahead = (read(f"e64_view_mixer/{n}.json") for n in ("result", "unknown_characters", "token_level_join", "where_the_network_is_ahead"))
    e67, e65 = read("e67_sentence_structure/result.json"), read("e65_view_mixer_at_scale/result.json")
    text = (ROOT / "data/minimind/test_own.txt").read_text(encoding="utf-8")
    z = np.load(ROOT / "data/e64/mm_token_learner.npz")
    bm, bn = z["learner"], z["network"]
    off = np.load(ROOT / "data/e64/mm_network.npz")["off"]
    # passages
    passages, start = [], 0
    while len(passages) < PASSAGES and start < len(text):
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        if end - start >= MIN_LEN:
            a, b = start, min(end, start + SHOWN)
            ks = [k for k in range(np.searchsorted(off[:, 0], a), len(off)) if off[k][1] <= b] if True else []
            ks = [k for k in ks if off[k][0] >= a]
            toks, last = [], a
            for k in ks:
                x, y = int(off[k][0]), int(off[k][1])
                if x < last:  # a piece of a character that an earlier token already covers
                    toks[-1]["m"] += float(bm[k])
                    toks[-1]["n"] += float(bn[k])
                    continue
                toks.append(dict(t=text[x:y], m=float(bm[k]), n=float(bn[k]), at=x - a))
                last = y
            for t in toks:
                t["m"], t["n"] = round(t["m"], 2), round(t["n"], 2)
            passages.append(dict(tokens=toks, characters=b - a, mixer=round(sum(t["m"] for t in toks) / (b - a), 3), network=round(sum(t["n"] for t in toks) / (b - a), 3)))
        start = end + 1
    # the tokens that carry the gap
    tot = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for k, (x, y) in enumerate(off):
        r = tot[text[x:y]]
        r[0] += bm[k]
        r[1] += bn[k]
        r[2] += 1
    top = sorted(tot.items(), key=lambda kv: -(kv[1][0] - kv[1][1]))[:14]
    gap_total = float(bm.sum() - bn.sum())
    carriers = [dict(token=t, count=c, mixer=round(m / c, 2), network=round(n / c, 2), share=round((m - n) / gap_total, 4)) for t, (m, n, c) in top]
    T = e64["texts"]
    add = dict(en=fix["texts"]["en"]["added_bits_per_character"], zh=0.0, mm=fix["texts"]["mm"]["added_bits_per_character"])
    texts = [dict(name=name, key=k, characters=T[k]["characters"]["test"], count_system=e64["count_system"][k], reference=round(T[k]["reference"], 3),
                  frozen=round(T[k]["arms"]["frozen"]["bits_per_character"] + add[k], 3), mixer=round(T[k]["arms"]["main"]["bits_per_character"] + add[k], 3), cpu_seconds=T[k]["arms"]["main"]["cpu_seconds"])
             for name, k in (("English", "en"), ("Chinese Wikipedia", "zh"), ("MiniMind's text", "mm"))]
    parts = {k: {a: round(v["mean"], 3) for a, v in T[k]["arm_minus_main"].items() if a in ("frequency", "no_passage", "no_content", "frozen")} for k in T}
    codes = dict(frequency=round(T["zh"]["arms"]["frequency"]["bits_per_character"], 3), shape=round(T["zh"]["arms"]["shape"]["bits_per_character"], 3),
                 company=round(T["zh"]["arms"]["main"]["bits_per_character"], 3), both=round(T["zh"]["arms"]["both"]["bits_per_character"], 3))
    jt = join["test"]
    data = dict(
        slice=dict(characters=jt["characters"], tokens=jt["tokens"], network=round(jt["network_bits_per_character"], 3), learner_characters=round(fix["main_with_the_charge"]["mm"], 3), learner_tokens=round(jt["learner_bits_per_character"], 3),
                   joined=round(jt["registered_share"]["joined_bits_per_character"], 3), gain=round(-jt["registered_share"]["joined_minus_network"]["mean"], 3), learner_better=round(jt["share_of_tokens_where_the_learner_is_better"], 3)),
        passages=passages, carriers=carriers, texts=texts, parts=parts, codes=codes,
        place=[dict(kind=r["kind"], share=round(r["share_of_tokens"], 3), mixer=round(r["mixer_bits_per_token"], 2), network=round(r["network_bits_per_token"], 2)) for r in ahead["tables"][0]["rows"]],
        earlier=[dict(kind=r["kind"], share=round(r["share_of_tokens"], 3), mixer=round(r["mixer_bits_per_token"], 2), network=round(r["network_bits_per_token"], 2)) for r in ahead["tables"][1]["rows"]],
        predictions=dict(held=sum(bool(v) for v in fix["predictions_corrected"].values()), of=len(fix["predictions_corrected"])))
    if e67:
        L = e67["learners"]
        data["structure"] = dict(learners=[dict(name=L[k]["name"], none=round(L[k]["arms"]["none"]["bits_per_character"], 3), found=round(L[k]["arms"]["found"]["bits_per_character"], 3), given=round(L[k]["arms"]["given"]["bits_per_character"], 3),
                                                found_classes=[c["most_frequent"][:6] for c in L[k]["found"]["since"][:4]]) for k in ("zh", "tok", "mm")],
                                 held=sum(bool(v) for v in e67["predictions"].values()), of=len(e67["predictions"]))
    if e65:
        data["scale"] = dict(curve=[dict(characters=int(k), bits=round(v, 3)) for k, v in sorted(e65["curve_on_the_slice"].items(), key=lambda kv: int(kv[0]))],
                             final=dict(characters=e65["slice"]["read_after_characters"], bits=round(e65["slice"]["bits_per_character"], 3)), network=round(e65["network"]["network_bits_per_character"], 3),
                             joined=round(e65["network"]["joined_bits_per_character"], 3), cpu_hours=round(e65["cost"]["cpu_seconds"] / 3600, 1))
    e68, e70 = read("e68_memory_used_better/result.json"), read("e70_best_learner_at_scale/result.json")
    if e70:  # the token learner over all of the text, made better step by step; each reads the slice in place
        rows = [dict(name="E65: the view mixer on tokens", bits=round(e70["e65"]["slice_bits_per_character"], 3), joined=round(e70["e65"]["joined_with_minimind_bits_per_character"], 3))]
        if e68:
            rows.append(dict(name="E68: the same memory used better", bits=round(e68["arms"]["full"]["slice_bits_per_character"], 3), joined=round(e68["arms"]["full"]["joined_with_minimind_bits_per_character"], 3)))
        rows.append(dict(name="E70: and the passage superposed", bits=round(e70["e70"]["slice_bits_per_character"], 3), joined=round(e70["e70"]["joined_with_minimind_bits_per_character"], 3)))
        e74 = read("e74_field_at_scale/result.json")
        if e74:
            rows.append(dict(name="E74: and the learned field of meaning images", bits=round(e74["e74"]["slice_bits_per_character"], 3), joined=round(e74["e74"]["joined_with_minimind_bits_per_character"], 3)))
        data["built"] = dict(rows=rows, network=round(e70["minimind_bits_per_character"], 3))
    e72, e73 = read("e72_field_of_meaning/result.json"), read("e73_vectors_learned/result.json")  # and E75 below
    if e72 and e73:  # the field of meaning images on the second half of the first 2^26 tokens
        A2, A3 = e72["arms"], e73["arms"]
        data["field"] = dict(rows=[dict(name="the learner (E64's settings)", bits=round(A2["tok_plain"]["bits_per_token"], 4)),
                                   dict(name="with the passage superposed", bits=round(A2["tok_bag"]["bits_per_token"], 4)),
                                   dict(name="with the field, fixed vectors", bits=round(A2["tok_field"]["bits_per_token"], 4)),
                                   dict(name="with the field, vectors learned", bits=round(A3["tok_learn"]["bits_per_token"], 4)),
                                   dict(name="learned field and passage", bits=round(A3["tok_learn_bag"]["bits_per_token"], 4))])
        e75 = read("e75_wider_vectors/result.json")
        if e75:
            data["field"]["rows"].append(dict(name="learned field, twice as wide", bits=round(e75["arms"]["tok_wide"]["bits_per_token"], 4)))
        for folder, arm, name in (("e76_sign_gains", "tok_gain", "read through each sign's gains"),
                                  ("e77_pair_vectors", "tok_pairs", "pairs of signs as well"),
                                  ("e78_scale_vectors", "tok_svec", "a vector for each time scale"),
                                  ("e78_scale_vectors", "tok_svec_reset", "cleared where a passage ends")):
            later = read(f"{folder}/result.json")
            if later and arm in later.get("arms", {}):
                data["field"]["rows"].append(dict(name=name, bits=round(later["arms"][arm]["bits_per_token"], 4)))
    reach = read("minimind_baseline/network_by_context_length.json")
    if reach:  # development: MiniMind given only the last k tokens
        data["reach"] = dict(points=[dict(k=int(k), bits=round(v, 3)) for k, v in sorted(reach["by_context_length"].items(), key=lambda kv: int(kv[0]))], learner=round(reach["full_context"]["learner"], 3))
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    page = (OUT.parent / "mixer_template.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (OUT.parent / "mixer.html").write_text(page, encoding="utf-8")  # the page with its data inside, so that it opens from a folder
    print(OUT, len(OUT.read_text()), "bytes;", len(passages), "passages;", sum(len(p["tokens"]) for p in passages), "tokens")


if __name__ == "__main__":
    main()
