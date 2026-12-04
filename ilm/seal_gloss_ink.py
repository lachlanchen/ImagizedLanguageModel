"""Font-independent 32-pixel typeset strips for the Shuowen FIT spelling inventory."""

from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

CELL = 32
SIZE = CELL * CELL
DEFAULT = Path(__file__).resolve().parents[1] / "models/seal_gloss_ink"
NEGATIVE = bytes(range(255, -1, -1))


class UnsupportedInk(ValueError):
    """One or more characters have no addressed native tile."""

    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__(
            "Unavailable character ink: "
            + ", ".join(f"U+{ord(c):04X}" for c in self.missing)
        )


class Ink:
    def __init__(self, keys, palette):
        self.keys = dict(keys)
        self.palette = dict(palette)
        if any(len(c) != 1 for c in self.keys) or set(self.keys.values()) != set(
            self.palette
        ):
            raise ValueError("Spelling inventory and physical palette differ")
        if any(
            len(blob) != SIZE or not any(blob) or sha256(blob).hexdigest() != key
            for key, blob in self.palette.items()
        ):
            raise ValueError("Invalid native tile")
        self.readings = defaultdict(list)
        for char in sorted(self.keys):
            self.readings[self.keys[char]].append(char)
        self._gray = {
            k: Image.frombytes("L", (CELL, CELL), v.translate(NEGATIVE))
            for k, v in self.palette.items()
        }

    @classmethod
    def load(cls, directory=DEFAULT, *, expected_sha256=None):
        directory = Path(directory)
        raw = (directory / "manifest.json").read_bytes()
        if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Unexpected painter manifest")
        receipt = json.loads(raw)
        if receipt["format"] != "seal-gloss-ink-v1":
            raise ValueError("Unknown painter format")

        def verified(name):
            raw = (directory / name).read_bytes()
            if sha256(raw).hexdigest() != receipt["files"][name]:
                raise ValueError("Changed painter asset: " + name)
            return raw

        records = json.loads(verified("glyphs.json"))
        keys = {r["char"]: r["key"] for r in records}
        if len(keys) != len(records):
            raise ValueError("Duplicate spelling address")
        order = sorted(set(keys.values()))
        raw = gzip.decompress(verified("tiles.bin.gz"))
        if len(raw) != len(order) * SIZE:
            raise ValueError("Truncated or trailing palette data")
        return cls(
            keys, {k: raw[i * SIZE : (i + 1) * SIZE] for i, k in enumerate(order)}
        )

    def coverage(self, text):
        """Preserve original positions, including missing glyphs and all physical aliases."""
        if not isinstance(text, str):
            raise TypeError("Expected Unicode text")
        keys = [self.keys.get(c) for c in text]
        missing = list(dict.fromkeys(c for c, k in zip(text, keys) if k is None))
        ambiguous = {
            c: list(self.readings[k])
            for c, k in zip(text, keys)
            if k is not None and len(self.readings[k]) > 1
        }
        return dict(
            supported=not missing, missing=missing, ambiguous=ambiguous, keys=keys
        )

    def render(self, text):
        """Encode one grayscale cell per code point, or one white column for empty output."""
        coverage = self.coverage(text)
        if coverage["missing"]:
            raise UnsupportedInk(coverage["missing"])
        image = Image.new("L", (max(1, CELL * len(text)), CELL), 255)
        for i, k in enumerate(coverage["keys"]):
            image.paste(self._gray[k], (i * CELL, 0))
        stream = BytesIO()
        image.save(stream, format="PNG", compress_level=6, optimize=False)
        return stream.getvalue()
