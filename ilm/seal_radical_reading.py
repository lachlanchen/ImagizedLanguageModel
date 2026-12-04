"""Read a seal photograph and return pictured openings derived from training entries."""

from hashlib import sha256
from pathlib import Path

from ilm.seal_gloss_ink import Ink
from ilm.seal_radical_posterior import Eye
from ilm.seal_radical_writer import Writer


ARMS = ("radical", "direct", "nearest", "prior")
MODELS = Path(__file__).resolve().parents[1] / "models"


class Reader:
    def __init__(self, eye, writer, ink):
        if set(eye.radicals) != set(writer.radicals):
            raise ValueError("Different radical inventories")
        self.eye, self.writer, self.ink = eye, writer, ink

    @classmethod
    def load(cls, models=MODELS):
        root = Path(models)
        return cls(Eye.load(root / "seal_radical_eye"), Writer.load(root / "seal_radical_writer"),
                   Ink.load(root / "seal_gloss_ink"))

    def read(self, image):
        """Accept only image bytes. Return predictions and the addressed output PNGs."""
        optical = self.eye.predict(image)
        if optical["nearest_id"] is None:
            decoded = dict(radical_top1=None, arms={arm: dict(gloss="") for arm in ARMS})
            stop = "abstain"
        else:
            decoded = self.writer.decode(optical)
            stop = "complete"
        pixels = {}
        for answer in decoded["arms"].values():
            coverage = self.ink.coverage(answer["gloss"])
            key = None
            if coverage["supported"]:
                png = self.ink.render(answer["gloss"])
                key = sha256(png).hexdigest()
                pixels[key] = png
            answer.update(stop=stop, png=key, missing=coverage["missing"], ambiguous=coverage["ambiguous"])
        decoded.update(q=self.writer.vector(optical["radicals"]).tolist(), neighbors=optical["neighbors"])
        return decoded, pixels
