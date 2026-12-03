#!/usr/bin/env python3
"""E80b (references/trained_engine_prepared_pages_protocol.md): the trained engine of E80 given
each page of E56 as the reader prepares it (ground, grain and tilt removed with the floor the
reader kept), in place of the grey page.

    python3 scripts/e80b_trained_engine_prepared_pages.py run     # readings, saved face by face
    python3 scripts/e80b_trained_engine_prepared_pages.py         # assemble result.json
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e55_page_image as e55  # noqa: E402
import e56_camera_page as e56  # noqa: E402
import e80_trained_engine_same_pages as e80  # noqa: E402
from ilm import lines  # noqa: E402

EVID = ROOT / "references/evidence/e80b_trained_engine_prepared_pages"
E56 = ROOT / "references/evidence/e56_camera_page/result.json"
E80 = ROOT / "references/evidence/e80_trained_engine_same_pages/result.json"
SETTINGS = e80.SETTINGS


def prepared(gray, floor):
    """The page as the reader prepares it before it cuts lines (`ilm.lines.photograph_to_lines`), dark print on white."""
    tilt = lines.page_tilt(lines.clean_page(gray, quiet=0.04))
    ink = lines.level(lines.clean_page(gray, floor=floor, quiet=0.04, ramp=0.3), tilt)
    return 255 - ink, tilt


def run():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    partial = EVID / "readings.json"
    res = json.loads(partial.read_text()) if partial.exists() else {}
    reader = json.loads(E56.read_text())
    truth = e80.truth_lines()
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    for k, (name, file, sha) in enumerate(e56.faces()):
        if name in res:
            continue
        t0 = time.time()
        page = e55.page_image(truth, ImageFont.truetype(str(e56.FONTS / file), e56.SIZE), e56.SIZE)
        pages = {}
        for level, kw in e56.LEVELS.items():
            gray = e56.camera(page, seed=k, **kw)
            floor = reader["faces"][name]["pages"][level]["floor"]
            image, tilt = prepared(gray, floor)
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp) / "page.png"
                Image.fromarray(image).save(png)
                pages[level] = dict(floor=floor, tilt=tilt)
                for tag, psm in SETTINGS.items():
                    t1 = time.time()
                    got = subprocess.run(["tesseract", str(png), "stdout", "--psm", psm, "-l", "eng"], capture_output=True, text=True, env=env)
                    pages[level][tag] = dict(lines=e80.normal(got.stdout), seconds=round(time.time() - t1, 2), returncode=got.returncode)
        res[name] = dict(kind="italic" if "Italic" in file else "upright", file=file, sha256=sha, seed=k, pages=pages)
        partial.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(k, name, {lv: [len(p[t]["lines"]) for t in SETTINGS] for lv, p in pages.items()}, round(time.time() - t0), flush=True)


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    R = json.loads((EVID / "readings.json").read_text())
    F = e56.faces()
    if len(R) != len(F):
        raise SystemExit(f"{len(R)} of {len(F)} faces read")
    reader, raw = json.loads(E56.read_text()), json.loads(E80.read_text())
    truth = e80.truth_lines()
    total, joined = sum(len(t) for t in truth), " ".join(truth)
    faces = {}
    for name, _, _ in F:
        r = R[name]
        assert reader["faces"][name]["sha256"] == r["sha256"] and reader["faces"][name]["seed"] == r["seed"], name
        pages = {}
        for level in e56.LEVELS:
            rec = dict(reader=reader["faces"][name]["pages"][level]["after"], floor=r["pages"][level]["floor"], tilt=r["pages"][level]["tilt"])
            for tag in SETTINGS:
                got = r["pages"][level][tag]["lines"]
                by_line = 0.0 if len(got) != len(truth) else 1 - sum(e80.distance(t, g) for t, g in zip(truth, got)) / total
                rec[tag] = dict(lines=len(got), by_line=by_line, as_page=1 - e80.distance(joined, " ".join(got)) / len(joined),
                                raw_as_page=raw["faces"][name]["pages"][level][tag]["as_page"], seconds=r["pages"][level][tag]["seconds"])
            pages[level] = rec
        faces[name] = dict(kind=r["kind"], file=r["file"], sha256=r["sha256"], seed=r["seed"], pages=pages)
    rng = np.random.default_rng(0)
    S = {}
    for level in e56.LEVELS:
        P = [f["pages"][level] for f in faces.values()]
        s = dict(reader=e80.stats([p["reader"] for p in P]))
        for tag in SETTINGS:
            s[tag] = dict(by_line=e80.stats([p[tag]["by_line"] for p in P]), as_page=e80.stats([p[tag]["as_page"] for p in P]),
                          lines_found=float(np.mean([p[tag]["lines"] == len(truth) for p in P])))
        better = max(SETTINGS, key=lambda t: s[t]["as_page"]["median"])
        raw_better = raw["summary"][level]["better_setting"]
        s["better_setting"] = better
        s["engine_on_the_raw_page"] = dict(setting=raw_better, **raw["summary"][level][raw_better]["as_page"])
        s["prepared_minus_raw"] = dict(medians=s[better]["as_page"]["median"] - raw["summary"][level][raw_better]["as_page"]["median"],
                                       per_face=e80.interval([p[better]["as_page"] - p[raw_better]["raw_as_page"] for p in P], rng))
        s["reader_minus_engine"] = dict(medians=s["reader"]["median"] - s[better]["as_page"]["median"],
                                        as_page=e80.interval([p["reader"] - p[better]["as_page"] for p in P], rng),
                                        by_line=e80.interval([p["reader"] - p[better]["by_line"] for p in P], rng))
        S[level] = s
    heavy = S["heavy"][S["heavy"]["better_setting"]]["as_page"]
    P = dict(preparation_was_the_larger_part=bool(heavy["median"] >= 0.90),
             easy_pages_change_little=bool(all(abs(S[lv]["prepared_minus_raw"]["medians"]) <= 0.010 for lv in ("clean", "mild", "medium"))),
             engine_not_behind_given_the_preparation=bool(S["heavy"]["reader_minus_engine"]["medians"] <= 0.010),
             engine_fails_less_often_given_the_preparation=bool(heavy["at_95_or_more"] > S["heavy"]["reader"]["at_95_or_more"]))
    lead = "in preparing the page" if P["engine_not_behind_given_the_preparation"] else "in the reading as well"
    res = dict(protocol="references/trained_engine_prepared_pages_protocol.md", engine=e80.engine_version(), settings=SETTINGS,
               pages_as_in=str(E56.relative_to(ROOT)), raw_engine_as_in=str(E80.relative_to(ROOT)), characters=total, faces=faces, summary=S,
               predictions=P, decisions=dict(the_readers_lead_at_the_heavy_level_is=lead))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary={lv: dict(reader=S[lv]["reader"]["median"], better=S[lv]["better_setting"],
                                            engine_prepared=S[lv][S[lv]["better_setting"]]["as_page"],
                                            engine_raw=S[lv]["engine_on_the_raw_page"]["median"],
                                            lines_found={t: S[lv][t]["lines_found"] for t in SETTINGS},
                                            reader_minus_engine=S[lv]["reader_minus_engine"]["as_page"]) for lv in e56.LEVELS},
                          predictions=P, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
