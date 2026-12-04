"""Freeze source-only encoder outputs for the registered cross-font translation comparison."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from ilm.visual_lm.translation_writer import Translator
from scripts.etym import visual_translation_partition as data
from scripts.etym import project_visual_translation_review_sources as source
from scripts import evaluate_duan_cross_font as duan
from scripts import resolve_visual_translation_ink as optical
from scripts.freeze_visual_usage import Archive

ROOT = data.corpus.ROOT
OUT = ROOT / "references/evidence/visual_translation_cross_font"
PROTO = ROOT / "references/visual_translation_cross_font_protocol.md"
PRIMARY = ROOT / "references/evidence/visual_sentence_translation"
MODEL = ROOT / "models/visual_translation_writer/genuine"
PRIMARY_SHA = "edcfc915ab72a2b8550a4bef0b8fbc8eb05c4c668e854ab0cc4d51f8a793633c"
ARMS = ("sans", "serif", "resolved")
H, require = data.H, data.require


def render(face, text):
    seq = []
    failures = []
    for i, ch in enumerate(text):
        if ch == " ":
            blob = bytes(1024)
            k = data.corpus.digest(blob)
            face.palette[k] = blob
            reason = None
        else:
            k, reason = face.glyph(ch)
        seq.append(k)
        if reason:
            failures.append(dict(position=i, codepoint=ord(ch), reason=reason))
    return seq, failures


def freeze(stage):
    pins = {}

    def pin(path, h):
        require(H(path) == h, "Unexpected binding " + path.name)
        pins[
            str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
        ] = h

    pin(PROTO, "f9cba5104f5c145b8c5b0df06f236fd0c8cb3538df6fe8348bcdb6652ed137ce")
    pin(source.RES, source.RES_SHA)
    pin(source.OUT, "d57f6230aa006eea5951e91ac5d1d6b4fbbd867302e1a0f4418ac9afecc93727")
    pin(
        data.RECEIPT, "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0"
    )
    pin(data.native.FONT, data.native.FONT_HASH)
    pin(duan.SERIF, duan.SERIF_SHA)
    pin(
        ROOT / "ilm/eye.py",
        "27a914fd2c99a0a4a682d7099fd1748e4d3d7d902cfa76f8303c2eb81271f14d",
    )
    pin(
        Path(duan.__file__),
        "45fbc31d822772dbbee42b68ce56610df500002ca85ca59d45e2d79e2acd2125",
    )
    pin(
        ROOT / "scripts/write_duan_cross_font.py",
        "e82e780fde581ce607bd25c5d5437364b1a0d9aa86d6f13ce5ed4460c7cfbbc5",
    )
    pin(PRIMARY / "freeze.json", PRIMARY_SHA)
    primary = json.loads((PRIMARY / "freeze.json").read_bytes())
    pin(PRIMARY / "students.npz", primary["files"]["students.npz"])
    fit_path = MODEL / "fit.json"
    pin(fit_path, "1f1b6c604c2eef758a2fd13be566c0284c3d84c9decbb0f0a41ae4308fd80215")
    for f, h in json.loads(fit_path.read_bytes())["files"].items():
        pin(MODEL / f, h)
    for p in [
        ROOT / "ilm/visual_lm/translation_writer.py",
        data.PUBLIC / "sources.jsonl",
        data.PUBLIC / "sources.zip",
    ]:
        pin(p, primary["bindings"][str(p.relative_to(ROOT))])
    char_path = data.corpus.OUT / "characters.json"
    pin(char_path, "e14fb93d92940a741de203cadf288a447aad0f27a0add0352ae740c7212c9995")
    pin(Path(__file__), H(Path(__file__)))
    pin(Path(optical.__file__), H(Path(optical.__file__)))
    originals = list(data.inputs())
    saved = np.load(PRIMARY / "students.npz", allow_pickle=False)["genuine"]
    require(saved.shape == (256, 1024), "Invalid canonical vectors")
    original = {s.id: (s, saved[i]) for i, s in enumerate(originals)}
    panel = json.loads(source.RES.read_bytes())["panel"]
    readings = json.loads(source.OUT.read_bytes())
    require(
        len(panel) == 32 and {r["id"] for r in panel} == readings.keys(),
        "Incomplete prebound panel",
    )
    student = Translator.load(MODEL)
    resolver = optical.StripResolver.load()
    require(
        resolver.bank == data.palette() and len(resolver.bank) == 5736,
        "Different FIT prototypes",
    )
    labels = {}
    for ch, k in json.loads(char_path.read_bytes()).items():
        labels.setdefault(k, []).append(ch)
    ambiguous_bank = {k: sorted(labels[k]) for k in resolver.keys if len(labels[k]) > 1}
    sans = duan.Typeface(data.native.FONT, "Noto Sans CJK TC")
    serif = duan.Typeface(duan.SERIF, "Noto Serif CJK TC")
    glyphs = {}
    cases = []
    arrays = {name: np.zeros((32, 1024), np.float32) for name in ARMS}
    with ZipFile(stage / "sources.zip", "w") as z:
        archive = Archive(z)
        for i, r in enumerate(panel):
            rid = r["id"]
            raw, prior = original[rid]
            txt = readings[rid]["zh"]
            ck, cm = render(sans, txt)
            sk, sm = render(serif, txt)
            require(
                not cm
                and data.png(ck, sans.palette) == raw.png
                and data.corpus.digest(raw.png)
                == readings[rid]["png_sha256"]
                == r["png_sha256"],
                "Canonical source differs",
            )
            stimuli = {"sans": raw.png}
            if not sm:
                stimuli["serif"] = data.png(sk, serif.palette)
                stimuli["resolved"] = resolver.resolve(stimuli["serif"])
            mapped = resolver.map_tiles(
                {k: serif.palette[k] for k in sk if k is not None}
            )
            for ch, c, s in zip(txt, ck, sk, strict=True):
                m, t = mapped[s] if s else (None, 0)
                stat = dict(
                    char=ch,
                    sans=c,
                    serif=s,
                    mapped=m,
                    fit=c in resolver.bank,
                    correct=m == c,
                    top_prototypes=t,
                    original_possible_labels=sorted(labels[c]),
                    mapped_possible_labels=sorted(labels[m]) if m else [],
                )
                require(
                    glyphs.setdefault(ch, stat) == stat, "Inconsistent glyph mapping"
                )
            addresses = {}
            for name, raw_png in stimuli.items():
                addresses[name] = archive.put(raw_png)
                v = student.condition(raw_png).vector
                require(
                    v.shape == (1024,)
                    and v.dtype == np.float32
                    and np.isfinite(v).all()
                    and abs(float(np.linalg.norm(v)) - 1) < 1e-5,
                    "Invalid encoder vector",
                )
                arrays[name][i] = v
            diff = float(np.max(np.abs(arrays["sans"][i] - prior)))
            require(diff <= 1e-5, "Canonical encoder exceeds registered tolerance")
            cases.append(
                dict(
                    id=rid,
                    domain=raw.domain,
                    component=raw.component,
                    png=addresses,
                    chars=list(txt),
                    missing=sm,
                    canonical_max_abs=diff,
                    canonical_byte_identical=arrays["sans"][i].tobytes()
                    == prior.tobytes(),
                )
            )
    np.savez(stage / "students.npz", **arrays)
    data.corpus.dump(stage / "sources.json", cases)
    data.corpus.dump(
        stage / "glyphs.json",
        dict(glyphs=glyphs, fit_shape_label_aliases=ambiguous_bank),
    )
    files = {p.name: H(p) for p in sorted(stage.iterdir())}
    data.corpus.dump(
        stage / "freeze.json",
        dict(
            bindings=pins,
            files=files,
            order="reservation panel",
            arms=ARMS,
            rows=len(cases),
            prototypes=len(resolver.keys),
            device="cpu",
            threads=1,
            missing_vectors="masked by source ledger, storage zero-filled",
        ),
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        with torch.inference_mode():
            freeze(stage)
        if OUT.exists():
            require(
                all(H(OUT / p.name) == H(p) for p in stage.iterdir()),
                "Incompatible existing freeze",
            )
        else:
            stage.rename(OUT)
    print("Source-only encoder freeze", H(OUT / "freeze.json"))


if __name__ == "__main__":
    main()
