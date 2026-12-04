"""Read an English derivative from the pixels of one proportionally printed word."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from ilm import derivative_ink as ink
from ilm.pictured_head_analysis import JointReader
from ilm.visual_lm.word_strip import WordStrip, normalize_strip

ROOT = Path(__file__).resolve().parents[1]
OPTICS = ROOT / "models/dictionary_parts/scan_front.safetensors"
OPTICS_SHA = "4ad108daa8fdfd62ad9e1598eff02cdafd3f3e035d7cb79579ed0b037848fefb"
MORPH = ROOT / "models/pictured_head_analysis"
MORPH_SHA = "b1f06fca61145d8e3994048078e514c2c4033066aa6aa0e2a872ed1dbecb6eb5"
MODES = ("greedy", "beam", "pooled", "literal")


def prefix_beam(weights, width=16):
    """Select candidate spellings by CTC prefix search, keeping separate blank and letter masses."""
    beam = {"": (1.0, 0.0)}
    letters = [chr(97 + j) for j in range(weights.shape[1] - 1)]
    for frame in weights.tolist():
        nxt = {}
        for prefix, (blank, letter) in beam.items():
            total = blank + letter
            here = nxt.setdefault(prefix, [0.0, 0.0])
            here[0] += total * frame[0]
            for ch, p in zip(letters, frame[1:]):
                if prefix.endswith(ch):
                    here[1] += letter * p
                    extension = blank * p
                else:
                    extension = total * p
                if extension:
                    nxt.setdefault(prefix + ch, [0.0, 0.0])[1] += extension
        ordered = sorted(nxt, key=lambda s: (-sum(nxt[s]), s))[:width]
        scale = sum(nxt[ordered[0]])
        beam = {s: (nxt[s][0] / scale, nxt[s][1] / scale) for s in ordered if sum(nxt[s]) > 0}
    return list(beam)


def load_gray(raw):
    with Image.open(BytesIO(raw)) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Supply one cropped dictionary headword")
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            paper = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(paper, rgba)
        return np.asarray(im.convert("L"))


def spelling_of_path(ids):
    return "".join(chr(96 + k) for i, k in enumerate(ids) if k and (i == 0 or k != ids[i - 1]))


class Reader:
    def __init__(self, front, morphology):
        self.front = front
        self.morphology = morphology

    @classmethod
    def load(cls):
        if sha256(OPTICS.read_bytes()).hexdigest() != OPTICS_SHA:
            raise ValueError("Scan model weights differ from the verified release")
        if sha256((MORPH / "fit.json").read_bytes()).hexdigest() != MORPH_SHA:
            raise ValueError("Morphology model differs from the verified release")
        front = WordStrip().cpu().eval()
        front.load_state_dict(load_file(str(OPTICS), device="cpu"))
        return cls(front, JointReader.load(MORPH))

    @torch.inference_mode()
    def frames(self, raw):
        frame = normalize_strip(load_gray(raw))
        if not frame.any():
            raise ValueError("The cropped image has no readable ink")
        logits = self.front(torch.from_numpy(frame)[None, None].float() / 255)[0]
        if logits.shape != (48, 27) or not torch.isfinite(logits).all():
            raise ValueError("Unexpected optical frame scores")
        probs = logits.double().softmax(-1).cpu().numpy()
        return probs, spelling_of_path(logits.argmax(-1).cpu().tolist())

    def parse(self, spelling, arm):
        if not 1 <= len(spelling) <= 16:
            return dict(head=spelling, arm=arm, base=None, affix=None, status="abstain",
                        reason="unsupported_optical_length", rule=None, witness=None)
        return self.morphology.predict(ink.answer(spelling), arm)

    def classify_candidates(self, weights, greedy):
        from ilm.ctc_mass_certificate import certify
        candidates = sorted({greedy, *prefix_beam(weights)})
        parsed = {s: self.parse(s, "joint") for s in candidates}

        def group(s):
            analysis = parsed[s]
            if analysis["status"] == "ok":
                return analysis["base"], analysis["affix"]
            return None

        cert = certify(weights, candidates, group)
        return parsed, cert

    @staticmethod
    def top_spellings(parsed, cert):
        top = cert["head_choice"]["value"]
        winning_pair = cert["pair_choice"]["value"]
        masses = cert["spelling_numerators"]
        compatible = []
        for s, r in parsed.items():
            pair = (r["base"], r["affix"]) if r["status"] == "ok" else None
            if pair == winning_pair:
                compatible.append(s)
        pooled = min(compatible, key=lambda s: (-int(masses[s]), s))
        return top, pooled

    def select(self, weights, greedy, mode, early=False):
        if mode not in MODES:
            raise ValueError("Unknown scan reading mode")
        if mode in ("greedy", "literal"):
            return self.parse(greedy, "literal" if mode == "literal" else "joint"), False
        if early:
            from ilm.ctc_mass_certificate import certify
            # A singleton spelling with more than half the path mass also dominates
            # its group's competitors under every deterministic morphological map.
            singleton = certify(weights, [greedy], lambda s: None)
            if singleton["head_choice"]["certified"]:
                return self.parse(greedy, "joint"), True
        parsed, cert = self.classify_candidates(weights, greedy)
        top, pooled = self.top_spellings(parsed, cert)
        return parsed[top if mode == "beam" else pooled], False

    def predict(self, raw, mode="greedy", *, early=False):
        weights, greedy = self.frames(raw)
        result, _ = self.select(weights, greedy, mode, early)
        return result

    def decisions(self, weights, greedy):
        parsed, cert = self.classify_candidates(weights, greedy)
        top, pooled = self.top_spellings(parsed, cert)
        arms = dict(greedy=parsed[greedy], literal=self.parse(greedy, "literal"), beam=parsed[top], pooled=parsed[pooled])
        cert["candidate_analyses"] = {s: [r["base"], r["affix"]] if r["status"] == "ok" else None
                                      for s, r in parsed.items()}
        return arms, cert

    def predict_all(self, raw):
        weights, greedy = self.frames(raw)
        arms, cert = self.decisions(weights, greedy)
        return dict(arms=arms, certificate=cert, input_sha256=sha256(raw).hexdigest(),
                    frame_weights_sha256=sha256(weights.astype("<f8", copy=False).tobytes()).hexdigest())
