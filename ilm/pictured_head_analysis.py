"""Counted edge edits for a pictured English headword, in its native 24-pixel atlas."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import takewhile
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm import derivative_ink as ink


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/pictured_head_analysis"
WORDNET = ROOT / "data/raw/visual_action_semantics/wordnet.zip"
WORDNET_SHA = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
MAX_KEY = 8
ORDINARY_WORD = re.compile(r"[a-z]+")


def digest(raw):
    return sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def alphabet():
    cells = sorted((digest(cell.tobytes()), cell.tobytes(), ch)
                   for ch, cell in zip(ink.ALPHABET, ink.atlas("primary"), strict=True))
    if len(set(h for h, _, _ in cells)) != len(cells):
        raise ValueError("Native glyph digest collision")
    return ({raw: i for i, (_, raw, _) in enumerate(cells)},
            "".join(ch for _, _, ch in cells))


def spelling(keys):
    letters = alphabet()[1]
    return "".join(letters[k] for k in keys)


def glyphs(text):
    letters = alphabet()[1]
    return bytes(letters.index(ch) for ch in text)


def native_rows(png, rows):
    """Read exact native tiles; the base gloss is never decoded by the fitter."""
    lookup, _ = alphabet()
    with Image.open(BytesIO(png)) as im:
        if im.format != "PNG" or im.width % ink.WIDTH or im.height != rows*ink.HEIGHT:
            raise ValueError("Incorrect native PNG geometry")
        if im.mode == "L":
            grey = np.asarray(im)
        else:
            rgba = np.asarray(im.convert("RGBA"))
            if (rgba[:, :, :3] != rgba[:, :, :1]).any() or (rgba[:, :, 3] != 255).any():
                raise ValueError("Expected opaque grayscale cells")
            grey = rgba[:, :, 0]
    white = np.uint8(255)
    result = []
    for i in range(min(rows, 3)):
        row = grey[i*ink.HEIGHT:(i+1)*ink.HEIGHT]
        used = np.flatnonzero((row != white).any(axis=0))
        length = int(used[-1])//ink.WIDTH+1 if len(used) else 0
        try:
            result.append(bytes(lookup[row[:, j*ink.WIDTH:(j+1)*ink.WIDTH].tobytes()]
                                for j in range(length)))
        except KeyError as exc:
            raise ValueError("Unrecognized primary glyph") from exc
    return result


def wordnet_names(path=WORDNET):
    if digest(path.read_bytes()) != WORDNET_SHA:
        raise ValueError("WordNet 3.0 archive differs from the registered source")
    words = set()
    with ZipFile(path) as archive:
        for part in ("noun", "verb", "adj", "adv"):
            with archive.open("wordnet/index."+part) as stream:
                for line in stream:
                    if line and not line.startswith(b" "):
                        words.add(line.split(b" ", 1)[0].decode("ascii"))
    return words


@dataclass(frozen=True, order=True)
class Rule:
    prefix: bool
    remove: bytes
    add: bytes
    affix: bytes

    def is_literal(self):
        letters = self.affix[:-1][::-1] if self.prefix else self.affix[1:]
        return not self.add and self.remove == letters


def operation(head, base, affix):
    marker = glyphs("-")
    prefix = affix.endswith(marker)
    if prefix == affix.startswith(marker) or len(affix) < 2:
        raise ValueError("Expected exactly one position marker on the affix")
    x, y = (head[::-1], base[::-1]) if prefix else (head, base)
    keep = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(x, y)))
    remove, add = x[keep:], y[keep:]
    if keep < 2 or len(remove) > 12 or len(add) > 8 or x == y:
        return None
    return x, Rule(prefix, remove, add, affix)


def tail_key(x, k):
    return x[len(x)-k:]


def fit_counts(rows):
    local = defaultdict(set)
    global_counts = defaultdict(set)
    witnesses = {}
    for row_id, family, head, base, affix in rows:
        observed = operation(head, base, affix)
        if observed is None:
            continue
        oriented, rule = observed
        global_counts[rule].add(family)
        for k in range(min(MAX_KEY, len(oriented))+1):
            key = (tail_key(oriented, k), rule)
            local[key].add(family)
            if key not in witnesses or row_id < witnesses[key]:
                witnesses[key] = row_id
    rules = sorted(global_counts)
    indices = {rule: i for i, rule in enumerate(rules)}
    return {"rules": [[r.prefix, r.remove.hex(), r.add.hex(), r.affix.hex(), len(global_counts[r])]
                      for r in rules],
            "keys": [[key.hex(), indices[rule], len(families), witnesses[key, rule]]
                     for (key, rule), families in sorted(local.items())]}


class JointReader:
    def __init__(self, state, names):
        self.names = names
        self.witnesses = state["witnesses"]
        self.tables = defaultdict(list)
        rules = [(Rule(prefix, bytes.fromhex(remove), bytes.fromhex(add), bytes.fromhex(affix)), support)
                 for prefix, remove, add, affix, support in state["rules"]]
        for key, index, count, witness in state["keys"]:
            rule, support = rules[index]
            self.tables[rule.prefix, bytes.fromhex(key)].append((rule, count, support, witness))

    @classmethod
    def load(cls, folder=MODEL):
        folder = Path(folder)
        receipt = json.loads((folder/"fit.json").read_bytes())
        raw = (folder/"rules.json.gz").read_bytes()
        if digest(raw) != receipt["files"]["rules.json.gz"]:
            raise ValueError("Fitted native rules have changed")
        if digest(Path(ink.FONTS["primary"]).read_bytes()) != receipt["font_sha256"]:
            raise ValueError("Primary font differs from the fitted atlas")
        state = json.loads(gzip.decompress(raw))
        return cls(state, wordnet_names())

    def predict(self, head_png, arm="joint"):
        if arm not in {"joint", "literal"}:
            raise ValueError("Expected joint or literal")
        head, = native_rows(head_png, 1)
        result = dict(head=spelling(head), base=None, affix=None, arm=arm,
                      status="abstain", rule=None, witness=None)
        if not ORDINARY_WORD.fullmatch(result["head"]):
            return result
        for k in range(min(MAX_KEY, len(head)), -1, -1):
            best, trace = None, None
            for prefix, x in ((True, head[::-1]), (False, head)):
                key = tail_key(x, k)
                for rule, count, global_support, witness in self.tables.get((prefix, key), ()):
                    if arm == "literal" and not rule.is_literal():
                        continue
                    keep = len(x)-len(rule.remove)
                    if keep < 2 or not x.endswith(rule.remove):
                        continue
                    edited = x[:keep]+rule.add
                    base = edited[::-1] if prefix else edited
                    text = spelling(base)
                    if base == head or not ORDINARY_WORD.fullmatch(text) or text not in self.names:
                        continue
                    rank = (-count, -global_support, base, rule.affix, not prefix, rule.remove, rule.add)
                    if best is None or rank < best:
                        best = rank
                        trace = (text, rule, key, count, global_support, witness)
            if trace is not None:
                text, rule, key, count, global_support, witness = trace
                group, source = self.witnesses[witness]
                return dict(result, base=text, affix=spelling(rule.affix), status="ok",
                            rule=dict(orientation="prefix" if rule.prefix else "suffix",
                                      key=spelling(key), key_length=k, remove=spelling(rule.remove),
                                      add=spelling(rule.add), affix=spelling(rule.affix),
                                      family_support=count, global_family_support=global_support,
                                      literal=rule.is_literal()),
                            witness=dict(id=witness, group=group, source=source))
        return result
