"""Split a pictured sentence with a literal or source-bound learned optical operation."""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from .natural_reason import CELL
from .optical_rewrite import optical_words


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def copy_address(item, splice):
    offset, width = item["offset"], item["width"]
    start = 0 if offset == "bos" else splice + offset
    if start < max(0, splice - 32) or start + width > splice:
        return None
    return start, start + width


class ClauseSplitter:
    def __init__(self, model_directory, arm):
        if arm not in ("literal", "referent"):
            raise ValueError(f"Unknown clause-split arm {arm!r}")
        self.arm = arm
        self.tables = defaultdict(lambda: defaultdict(list))
        self.ink = {}
        with ZipFile(Path(model_directory) / "operations.zip") as z:
            model = json.loads(z.read("operations.json"))
            if model["schema"] != 1:
                raise ValueError("Unsupported clause-split model")
            for key, action, support, denominator in model["rules"]:
                bound = any(isinstance(v, dict) for v in action)
                if bound and arm == "literal":
                    continue
                left, old, right = (tuple(bytes.fromhex(k) for k in part) for part in key)
                shape = len(left), len(old), len(right)
                if (max(shape[0], shape[2]) > 2 or shape[1] > 8 or not sum(shape)
                        or action.count(None) != 1 or len(action) > 12
                        or not 2 <= support <= denominator or 4 * support < denominator):
                    raise ValueError("Invalid clause operation")
                for v in action:
                    if isinstance(v, str) and v not in self.ink:
                        ink = z.read("ink/" + v)
                        if sha256(ink).hexdigest() != v or not ink or len(ink) % CELL**2:
                            raise ValueError("Invalid output word image")
                        self.ink[v] = ink
                order = (-sum(shape), -min(shape[0], shape[2]), -Fraction(support, denominator),
                         -support, -int(bound))
                stable = canonical([key, action])
                self.tables[shape][(left, old, right)].append(
                    (order, stable, action, support, denominator))

    def answer(self, image):
        words = optical_words(image)
        n = len(words)
        abstain = {"arm": self.arm, "split": False, "source_words": n}
        if not 6 <= n <= 100:
            return [words], {**abstain, "reason": "source_length"}
        hashes = [sha256(w).digest() for w in words]
        best = None
        for (l, width, r), table in self.tables.items():
            for i in range(3, n - width - 2):
                k = tuple(hashes[i-l:i]), tuple(hashes[i:i+width]), tuple(hashes[i+width:i+width+r])
                for order, stable, action, support, denom in table.get(k, ()):
                    rank = (*order, i, stable)
                    if best is not None and rank >= best[0]:
                        continue
                    copy = next((v for v in action if isinstance(v, dict)), None)
                    span = copy_address(copy, i) if copy else None
                    if copy and span is None:
                        continue
                    size = n - width + len(action) - 1 + (copy["width"] - 1 if copy else 0)
                    if size > 100:
                        continue
                    best = rank, i, width, action, span, stable, support, denom
        if best is None:
            return [words], {**abstain, "reason": "no_applicable_operation"}
        _, i, width, action, span, stable, support, denom = best
        sentences = [words[:i]]
        copy_target = None
        for part in action:
            if part is None:
                sentences.append([])
            elif isinstance(part, dict):
                copy_target = len(sentences[-1])
                sentences[-1].extend(words[span[0]:span[1]])
            else:
                sentences[-1].append(self.ink[part])
        sentences[-1].extend(words[i+width:])
        return sentences, dict(arm=self.arm, split=True, source_words=n, splice=i, consumed=width,
                               copy_span=list(span) if span else None, copy_target=copy_target, support=support,
                               denominator=denom, operation=sha256(stable.encode()).hexdigest())
