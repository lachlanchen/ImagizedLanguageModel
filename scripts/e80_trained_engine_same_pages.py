#!/usr/bin/env python3
"""E80 (references/trained_engine_same_pages_protocol.md): a trained engine on the pages of E56.

The 50 faces, the passage, the four levels and the seeds of E56 give the same pixels
again (`e55.page_image`, `e56.camera`). Each grey page is handed to Tesseract (English
model, as installed) under its default page segmentation and as one block of text.
Scores: the line rule of E56, and the page as one string. The reader's scores are
read from E56's frozen result.

    python3 scripts/e80_trained_engine_same_pages.py run     # readings, saved face by face
    python3 scripts/e80_trained_engine_same_pages.py         # assemble result.json
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e55_page_image as e55  # noqa: E402
import e56_camera_page as e56  # noqa: E402

EVID = ROOT / "references/evidence/e80_trained_engine_same_pages"
SETTINGS = {"default": "3", "block": "6"}
MAP = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "−": "-"})


def distance(a, b):
    """Edit distance of two strings (insertions, deletions and substitutions cost one)."""
    if not a or not b:
        return len(a) + len(b)
    x = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    y = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    idx = np.arange(len(y) + 1)
    d = idx.copy()
    for i in range(len(x)):
        cur = np.empty_like(d)
        cur[0] = i + 1
        cur[1:] = np.minimum(d[1:] + 1, d[:-1] + (y != x[i]))
        d = np.minimum.accumulate(cur - idx) + idx  # insertions along the row
    return int(d[-1])


def normal(text):
    out = []
    for line in unicodedata.normalize("NFKC", text).translate(MAP).replace("\f", "\n").split("\n"):
        line = " ".join(line.split())
        if line:
            out.append(line)
    return out


def truth_lines():
    test = e47.text_of("test")
    text = test[e56.START * 64 : e56.START * 64 + e56.LINES * e56.WIDTH].replace("\n", " ")
    return [t for t in (" ".join(text[i : i + e56.WIDTH].split()) for i in range(0, len(text), e56.WIDTH)) if t]


def engine_version():
    v = subprocess.run(["tesseract", "--version"], capture_output=True, text=True)
    return (v.stdout or v.stderr).splitlines()[:2]


def run():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    partial = EVID / "readings.json"
    res = json.loads(partial.read_text()) if partial.exists() else {}
    truth = truth_lines()
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    for k, (name, file, sha) in enumerate(e56.faces()):
        if name in res:
            continue
        t0 = time.time()
        page = e55.page_image(truth, ImageFont.truetype(str(e56.FONTS / file), e56.SIZE), e56.SIZE)
        pages = {}
        for level, kw in e56.LEVELS.items():
            gray = e56.camera(page, seed=k, **kw)
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp) / "page.png"
                Image.fromarray(gray).save(png)
                pages[level] = {}
                for tag, psm in SETTINGS.items():
                    t1 = time.time()
                    got = subprocess.run(["tesseract", str(png), "stdout", "--psm", psm, "-l", "eng"], capture_output=True, text=True, env=env)
                    pages[level][tag] = dict(lines=normal(got.stdout), seconds=round(time.time() - t1, 2), returncode=got.returncode)
        res[name] = dict(kind="italic" if "Italic" in file else "upright", file=file, sha256=sha, seed=k, pages=pages)
        partial.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(k, name, {lv: [len(p[t]["lines"]) for t in SETTINGS] for lv, p in pages.items()}, round(time.time() - t0), flush=True)


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    return dict(median=float(np.median(v)), mean=float(v.mean()), lowest=float(v.min()), at_95_or_more=float((v >= 0.95).mean()),
                below_90=float((v < 0.90).mean()), pages=int(len(v)))


def interval(d, rng):
    d = np.asarray(d, dtype=np.float64)
    boot = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)])
    return dict(median=float(np.median(d)), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)))


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    R = json.loads((EVID / "readings.json").read_text())
    F = e56.faces()
    if len(R) != len(F):
        raise SystemExit(f"{len(R)} of {len(F)} faces read")
    reader = json.loads((ROOT / "references/evidence/e56_camera_page/result.json").read_text())
    truth = truth_lines()
    total, joined = sum(len(t) for t in truth), " ".join(truth)
    faces = {}
    for name, _, _ in F:
        r = R[name]
        assert reader["faces"][name]["sha256"] == r["sha256"] and reader["faces"][name]["seed"] == r["seed"], name
        pages = {}
        for level in e56.LEVELS:
            rec = dict(reader=reader["faces"][name]["pages"][level]["after"])
            for tag in SETTINGS:
                got = r["pages"][level][tag]["lines"]
                by_line = 0.0 if len(got) != len(truth) else 1 - sum(distance(t, g) for t, g in zip(truth, got)) / total
                as_page = 1 - distance(joined, " ".join(got)) / len(joined)
                rec[tag] = dict(lines=len(got), by_line=by_line, as_page=as_page, seconds=r["pages"][level][tag]["seconds"])
            pages[level] = rec
        faces[name] = dict(kind=r["kind"], file=r["file"], sha256=r["sha256"], seed=r["seed"], pages=pages)
    rng = np.random.default_rng(0)
    S = {}
    for level in e56.LEVELS:
        P = [f["pages"][level] for f in faces.values()]
        kinds = [f["kind"] for f in faces.values()]
        s = dict(reader=stats([p["reader"] for p in P]))
        for tag in SETTINGS:
            s[tag] = dict(by_line=stats([p[tag]["by_line"] for p in P]), as_page=stats([p[tag]["as_page"] for p in P]),
                          lines_found=float(np.mean([p[tag]["lines"] == len(truth) for p in P])),
                          upright=stats([p[tag]["as_page"] for p, k in zip(P, kinds) if k == "upright"]),
                          italic=stats([p[tag]["as_page"] for p, k in zip(P, kinds) if k == "italic"]),
                          seconds_median=float(np.median([p[tag]["seconds"] for p in P])))
        better = max(SETTINGS, key=lambda t: s[t]["as_page"]["median"])
        s["better_setting"] = better
        s["reader_minus_engine"] = dict(
            as_page=interval([p["reader"] - p[better]["as_page"] for p in P], rng),
            by_line=interval([p["reader"] - p[better]["by_line"] for p in P], rng),
            medians=s["reader"]["median"] - s[better]["as_page"]["median"])
        S[level] = s
    gap = {lv: S[lv]["reader_minus_engine"]["medians"] for lv in e56.LEVELS}
    P = dict(clean_is_easy_for_the_engine=bool(S["clean"][S["clean"]["better_setting"]]["as_page"]["median"] >= 0.985),
             reader_level_on_clean_mild_medium=bool(all(abs(gap[lv]) <= 0.010 for lv in ("clean", "mild", "medium"))),
             engine_reads_heavy=bool(S["heavy"][S["heavy"]["better_setting"]]["as_page"]["median"] >= 0.93),
             engine_fails_less_often_heavy=bool(S["heavy"][S["heavy"]["better_setting"]]["as_page"]["at_95_or_more"] > S["heavy"]["reader"]["at_95_or_more"]),
             line_rule_costs_little_clean=bool(S["clean"]["block"]["lines_found"] >= 0.90))
    verdict = {lv: ("level" if abs(g) <= 0.010 else "behind" if g < 0 else "ahead") for lv, g in gap.items()}
    res = dict(protocol="references/trained_engine_same_pages_protocol.md", engine=engine_version(), settings=SETTINGS,
               pages_as_in="references/evidence/e56_camera_page/result.json", characters=total, faces=faces, summary=S,
               predictions=P, decisions=dict(level_with_a_trained_engine=P["reader_level_on_clean_mild_medium"], by_level=verdict))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary={lv: dict(reader=S[lv]["reader"]["median"], better=S[lv]["better_setting"],
                                            engine=S[lv][S[lv]["better_setting"]]["as_page"]["median"],
                                            engine_by_line=S[lv][S[lv]["better_setting"]]["by_line"]["median"],
                                            engine_at_95=S[lv][S[lv]["better_setting"]]["as_page"]["at_95_or_more"],
                                            reader_at_95=S[lv]["reader"]["at_95_or_more"]) for lv in e56.LEVELS},
                          predictions=P, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
