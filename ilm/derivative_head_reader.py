"""Recover the base and affix of a pictured head with the frozen lexical reader."""

from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from ilm import derivative_ink as ink
from ilm.derivative_source_adapter import grid
from ilm.visual_lm import word_derivation as old
from scripts.etym.prepare_affix_definitions import WN, definition, usable

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "models/derivative_head_reader/ascii32.ink.gz"
ATLAS_RAW_SHA = "340ff7484ae996974ff4f6d6bd4d3191d585c02663dbb4ef7a4759aed1651aa4"
PRIMARY_SHA = "708aedcf413242dcf6f79239ed95b902f3a1a4ac51765768348f32f3d52ab073"
FIT_SHA = "828677d12768a76f7adda02bf6cff926c119aeb369d69c5c45a61456847f4762"
WN_SHA = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
RELATIONS = ("base", "prefix", "suffix")


def require_digest(raw, expected, name):
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")


def crop_head(page_png):
    """Crop the original top row and remove whole white cells at its right edge."""
    pixels = grid(page_png)[: ink.HEIGHT]
    visible = np.flatnonzero(np.any(pixels != 255, axis=0))
    count = int(visible[-1]) // ink.WIDTH + 1 if len(visible) else 1
    out = BytesIO()
    Image.fromarray(pixels[:, : count * ink.WIDTH]).save(
        out, format="PNG", compress_level=4
    )
    return out.getvalue()


def read_head(head_png):
    with Image.open(BytesIO(head_png)) as image:
        if image.format != "PNG" or image.mode != "L" or image.n_frames != 1:
            raise ValueError("Expected one grayscale PNG")
        n, rem = divmod(image.width, ink.WIDTH)
        if image.height != ink.HEIGHT or rem or not 1 <= n <= 32:
            raise ValueError("Expected one row of 1 to 32 native character cells")
        pixels = np.asarray(image)
    exact = ink.optical_reference()[0]
    chars = []
    for tile in pixels.reshape(ink.HEIGHT, n, ink.WIDTH).transpose(1, 0, 2):
        char = exact.get(tile.tobytes())
        if char is None or char == " ":
            raise ValueError(
                "Head must contain only visible, exact primary-atlas cells"
            )
        chars.append(char)
    return "".join(chars)


def analyze(head, raw):
    base = raw["base"]
    if not re.fullmatch("[a-z]+", base or "") or base == head:
        base = None
    prefix = re.fullmatch("([a-z]+)-?", raw["prefix"] or "")
    suffix = re.fullmatch("-?([a-z]+)", raw["suffix"] or "")
    affixes = {}
    distances = dict(prefix=None, suffix=None)
    literal = dict(prefix=None, suffix=None)
    if prefix:
        affixes["prefix"] = prefix[1] + "-"
        literal["prefix"] = head.startswith(prefix[1])
        if base:
            distances["prefix"] = Levenshtein.distance(prefix[1] + base, head)
    if suffix:
        affixes["suffix"] = "-" + suffix[1]
        literal["suffix"] = head.endswith(suffix[1])
        if base:
            distances["suffix"] = Levenshtein.distance(base + suffix[1], head)

    affix = None
    if len(affixes) == 1:
        affix = next(iter(affixes.values()))
    elif base and len(affixes) == 2:
        ranks = {k: (distances[k], not literal[k]) for k in affixes}
        if ranks["prefix"] != ranks["suffix"]:
            affix = affixes[min(ranks, key=ranks.get)]
    if not base:
        reason = "invalid_base"
    elif not affixes:
        reason = "no_valid_affix"
    elif not affix:
        reason = "unresolved_tie"
    else:
        reason = None
    return dict(
        head=head,
        base=base,
        affix=affix,
        status="ok" if reason is None else "abstain",
        reason=reason,
        raw=raw,
        distances=distances,
        literal_boundary=literal,
    )


class Reader:
    def __init__(self, model, symbols, canonical):
        self.model = model
        self.symbols = symbols
        self.readings = {v: k for k, v in symbols.items()}
        self.keys = {name: tuple(symbols[ch] for ch in name) for name in RELATIONS}
        for name, key in self.keys.items():
            require_digest(b"".join(key), canonical[name], name)
            if key not in model.relations:
                raise ValueError(f"Missing pretrained relation {name}")

    @classmethod
    def load(cls, weights=old.DEFAULT):
        weights = Path(weights)
        receipt = weights.with_name("fit.json").read_bytes()
        require_digest(receipt, FIT_SHA, "original fit receipt")
        fit = json.loads(receipt)
        require_digest(
            Path(old.__file__).read_bytes(),
            fit["bindings"]["model"],
            "original selector",
        )
        require_digest(weights.read_bytes(), fit["weights"], "original weights")
        require_digest(ink.atlas("primary").tobytes(), PRIMARY_SHA, "primary atlas")
        atlas = gzip.decompress(ATLAS.read_bytes())
        require_digest(atlas, ATLAS_RAW_SHA, "original ASCII ink")
        width = old.SIDE**2
        symbols = {
            ch: atlas[i * width : (i + 1) * width] for i, ch in enumerate(ink.ALPHABET)
        }
        return cls(
            old.WordDerivation.load(weights), symbols, fit["bindings"]["canonical_keys"]
        )

    def predict(self, head_png, arm="program"):
        if arm not in ("program", "nearest"):
            raise ValueError("Choose program or nearest")
        head = read_head(head_png)
        word = tuple(self.symbols[ch] for ch in head)
        raw, hashes = {}, {}
        for name, key in self.keys.items():
            result = self.model.predict(word, key, arm)
            hashes[name] = [sha256(tile).hexdigest() for tile in result]
            raw[name] = (
                "".join(self.readings[tile] for tile in result)
                if all(tile in self.readings for tile in result)
                else None
            )
        return dict(analyze(head, raw), arm=arm, raw_ink=hashes)


@lru_cache(maxsize=1)
def _first_senses():
    """Index lemma addresses only. Definitions are read by individual offset."""
    with WN.open("rb") as fh:
        digest = sha256()
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != WN_SHA:
        raise ValueError("Unexpected WordNet archive")
    first = {}
    with ZipFile(WN) as archive:
        for pos in ("noun", "verb", "adj", "adv"):
            with archive.open("wordnet/index." + pos) as index:
                for line in index:
                    if line.startswith(b" "):
                        continue
                    fields = line.split()
                    count = int(fields[2])
                    first.setdefault(
                        fields[0].decode("ascii"), (pos, fields[-count].decode("ascii"))
                    )
    return first


@lru_cache(maxsize=4096)
def _base_sense(word):
    entry = _first_senses().get(word)
    if entry is None:
        return None
    pos, offset = entry
    with ZipFile(WN) as archive, archive.open("wordnet/data." + pos) as records:
        records.seek(int(offset))
        line = records.readline()
    if line.split(b" ", 1)[0] != offset.encode("ascii"):
        raise ValueError("WordNet synset offset mismatch")
    text = definition(line.split(b" | ", 1)[1].decode("utf8"))
    return (text, pos, offset) if usable(text) else None


def read_base_sense(word):
    """Return the indexed first definition and its address if it is renderable."""
    if not re.fullmatch("[a-z]+", word or ""):
        return None
    result = _base_sense(word)
    if result is None:
        return None
    text, pos, offset = result
    return text, dict(pos=pos, rank=1, offset=offset)
