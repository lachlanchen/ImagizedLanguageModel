"""E20 (references/sound_in_shape_protocol.md): bits of a character's reading given
by its phonetic component, for four stages of Chinese, leave-one-out.

Writes references/evidence/e20_sound_in_shape/result.json.
"""

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence/e20_sound_in_shape"
LAM, ALPHA, SEED, BOOT = 1.0, 0.5, 20261130, 2000
TONES = str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ", "aaaaeeeeiiiioooouuuuüüüünnnm")
MC_INIT = sorted(["tsrh", "dzr", "tsr", "tsyh", "dzy", "tsy", "trh", "tr", "dr", "nr", "sr", "zr", "tsh", "dz", "ts", "th", "ph", "kh",
                  "ng", "ny", "sy", "zy", "p", "b", "m", "t", "d", "n", "l", "s", "z", "k", "g", "x", "h", "y", "'", "ʔ"], key=len, reverse=True)
OC_VOWEL = re.compile(r"[aeiouɯəɛɔɐɑæøyɨʉ]")


def strip_initial(s, initials):
    for i in initials:
        if s.startswith(i) and len(s) > len(i):
            return s[len(i):]
    return s


def mandarin(r):
    v = (r.get("readings") or {}).get("mandarin")
    if not v:
        return None
    s = v[0].translate(TONES).lower()
    return s, strip_initial(s, ["zh", "ch", "sh"] + list("bpmfdtnlgkhjqxrzcsyw"))


def cantonese(r):
    v = (r.get("readings") or {}).get("cantonese")
    if not v:
        return None
    s = re.sub(r"\d", "", v[0].lower())
    return s, strip_initial(s, ["ng", "gw", "kw"] + list("bpmfdtnlgkhzcsjw"))


def middle(r):
    v = ((r.get("wiktionary") or {}).get("readings") or {}).get("middle_chinese")
    if not v:
        return None
    s = re.sub(r"[XH]$", "", v[0].strip())
    return s, strip_initial(s, MC_INIT)


def old(r):
    v = ((r.get("wiktionary") or {}).get("readings") or {}).get("old_chinese_zhengzhang")
    if not v:
        return None
    s = v[0].strip("/ *").replace("*", "")
    m = OC_VOWEL.search(s)
    rime = s[m.start():] if m else s
    return rime, rime


STAGES = {"old_chinese": old, "middle_chinese": middle, "cantonese": cantonese, "mandarin": mandarin}


def information(chars, series_of, label_of):
    """Per-character (bits gained, reference bits, series id) under the registered
    leave-one-out estimator. The reference distribution is smoothed by ALPHA so that
    a class seen nowhere else has a finite cost (a clarification of the protocol,
    fixed before any number was seen)."""
    total = Counter(label_of[c] for c in chars)
    K, M = len(total) + 1, len(chars)
    members = defaultdict(list)
    for c in chars:
        members[series_of[c]].append(c)
    gain, ref, sid = [], [], []
    ids = {s: i for i, s in enumerate(members)}
    for s, ms in members.items():
        cnt = Counter(label_of[m] for m in ms)
        own = label_of.get(s) if s not in ms else None  # the component's own reading, when it is not itself a member
        for c in ms:
            y = label_of[c]
            u = (total[y] - 1 + ALPHA) / (M - 1 + ALPHA * K)
            n_y = cnt[y] - 1 + (1 if own == y else 0)
            N = len(ms) - 1 + (1 if own is not None else 0)
            q = (n_y + LAM * u) / (N + LAM) if N > 0 else u
            gain.append(np.log2(q / u))
            ref.append(-np.log2(u))
            sid.append(ids[s])
    return np.array(gain), np.array(ref), np.array(sid)


def summary(gain, ref, sid, rng):
    n_series = sid.max() + 1
    g_s = np.bincount(sid, gain, n_series)
    r_s = np.bincount(sid, ref, n_series)
    c_s = np.bincount(sid, minlength=n_series).astype(float)
    draws = rng.integers(0, n_series, (BOOT, n_series))
    bits = g_s[draws].sum(1) / c_s[draws].sum(1)
    share = g_s[draws].sum(1) / r_s[draws].sum(1)
    return dict(bits=float(gain.mean()), bits_interval=[float(np.percentile(bits, 2.5)), float(np.percentile(bits, 97.5))],
                share_removed=float(gain.sum() / ref.sum()), share_interval=[float(np.percentile(share, 2.5)), float(np.percentile(share, 97.5))],
                reference_bits=float(ref.mean()), characters=int(len(gain)), series=int(n_series),
                characters_alone_in_series=int((c_s[sid] == 1).sum())), bits, share


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    rows = [json.loads(line) for line in gzip.open(ROOT / "data/etym/build/zh_characters.jsonl.gz", "rt", encoding="utf-8")]
    by = {r["char"]: r for r in rows}
    phon = {r["char"]: r["formation"]["phonetic"] for r in rows if (r.get("formation") or {}).get("phonetic")}
    sem = {r["char"]: r["formation"]["semantic"] for r in rows if (r.get("formation") or {}).get("semantic")}
    labels = {stage: {c: v for c, v in ((r["char"], fn(r)) for r in rows) if v} for stage, fn in STAGES.items()}
    common = [c for c in phon if all(c in labels[s] for s in STAGES)]
    rng = np.random.default_rng(SEED)
    res = dict(protocol="references/sound_in_shape_protocol.md", lam=LAM, reference_smoothing=ALPHA, own=dict(), common=dict(),
               shuffled_control=dict(), semantic_component=dict(), common_characters=len(common))
    boots = {}
    for stage in STAGES:
        for which, idx in (("syllable", 0), ("rime", 1)):
            lab = {c: v[idx] for c, v in labels[stage].items()}
            chars = [c for c in phon if c in lab]
            s, _, _ = summary(*information(chars, phon, lab), rng)
            s["classes"] = len(set(lab[c] for c in chars))
            res["own"].setdefault(stage, {})[which] = s
            cc = [c for c in common]
            s2, b_bits, b_share = summary(*information(cc, phon, lab), np.random.default_rng(SEED))
            s2["classes"] = len(set(lab[c] for c in cc))
            res["common"].setdefault(stage, {})[which] = s2
            boots[(stage, which)] = b_share
            perm = np.random.default_rng(SEED + 1).permutation(len(chars))
            shuffled = {c: phon[chars[j]] for c, j in zip(chars, perm)}
            res["shuffled_control"].setdefault(stage, {})[which] = summary(*information(chars, shuffled, lab), rng)[0]
            sc = [c for c in sem if c in lab]
            res["semantic_component"].setdefault(stage, {})[which] = summary(*information(sc, sem, lab), rng)[0]
    d = boots[("old_chinese", "rime")] - boots[("mandarin", "rime")]
    d2 = boots[("middle_chinese", "rime")] - boots[("mandarin", "rime")]
    order = [res["common"][s]["rime"]["share_removed"] for s in ("old_chinese", "middle_chinese", "mandarin")]
    res["old_minus_mandarin_rime_share"] = dict(mean=float(order[0] - order[2]), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    res["middle_minus_mandarin_rime_share"] = dict(mean=float(order[1] - order[2]), lo=float(np.percentile(d2, 2.5)), hi=float(np.percentile(d2, 97.5)))
    man, ctl = res["own"]["mandarin"]["syllable"], res["shuffled_control"]["mandarin"]["syllable"]
    res["decisions"] = dict(
        shape_carries_sound=bool(man["bits_interval"][0] > 0 and man["bits_interval"][0] > ctl["bits_interval"][1]),
        hint_sharper_for_older_stages=bool(order[0] >= order[1] >= order[2] and res["old_minus_mandarin_rime_share"]["lo"] > 0))
    EVID.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for part in ("own", "common", "shuffled_control", "semantic_component"):
        for stage in STAGES:
            print(part, stage, {w: (round(v["bits"], 3), [round(x, 3) for x in v["bits_interval"]], round(v["share_removed"], 3), v["characters"], v.get("classes"))
                                for w, v in res[part][stage].items()})
    print(res["old_minus_mandarin_rime_share"], res["middle_minus_mandarin_rime_share"], res["decisions"])


if __name__ == "__main__":
    main()
