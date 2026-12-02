"""A pooled optical span scorer for initial subject slots in a frozen literal split."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix

from .clause_split import ClauseSplitter, canonical
from .natural_reason import CELL
from .optical_rewrite import optical_words


# A separate categorical bank per column. All word and glyph identities come from pixels.
BANKS = (
    ("width", 4), ("start", 34), ("end", 34), ("start_distance", 33), ("end_gap", 33),
    ("page_decile", 11), ("width_start", 136), ("width_gap", 132),
    ("before_word", 4096), ("start_word", 4096), ("end_word", 4096), ("after_word", 4096),
    ("first_glyph", 512), ("last_glyph", 512), ("first_length", 17), ("last_length", 17),
    ("width_caps", 64), ("initial_cap_start", 68), ("final_cap_gap", 66),
    ("width_after_word", 4096), ("initial_cap_before_word", 4096),
    ("final_cap_after_word", 4096), ("width_splice_word", 4096),
)
OFFSETS = np.cumsum([0] + [n for _, n in BANKS[:-1]], dtype=np.int32)
DIM = sum(n for _, n in BANKS)


def describe(ink, capital_hashes):
    first = sha256(ink[:CELL**2]).digest()
    last = sha256(ink[-CELL**2:]).digest()
    def bucket(h, n):
        return 1 + int.from_bytes(h[:4], "little") % (n - 1)
    return (bucket(sha256(ink).digest(), 4096), bucket(first, 512), bucket(last, 512),
            min(16, len(ink) // CELL**2), int(first in capital_hashes))


@lru_cache(maxsize=128)
def candidates(splice):
    return tuple((i, i+n) for i in range(max(0, splice-32), splice)
                 for n in range(1, min(4, splice-i)+1))


def feature_indices(descriptions, splice):
    """Encode every candidate in the fixed public address order."""
    n = len(descriptions)
    if not isinstance(splice, (int, np.integer)) or not 0 <= splice <= n:
        raise ValueError("Splice must be a source-word boundary")
    spans = candidates(splice)
    if not spans:
        return np.empty((0, len(BANKS)), dtype=np.int32)
    start, end = np.asarray(spans, dtype=np.int32).T
    width = end-start-1
    # Surround the optical descriptor array with a zero-valued boundary sentinel.
    desc = np.zeros((n+2, 5), dtype=np.int32)
    desc[1:-1] = descriptions
    prior, first, last, after = desc[start], desc[start+1], desc[end], desc[end+1]
    a, b, gap = np.minimum(start,33), np.minimum(end,33), splice-end
    caps = prior[:,4]*8 + first[:,4]*4 + last[:,4]*2 + after[:,4]
    columns = (width, a, b, splice-start, gap, (10*start)//max(n,1), width*34+a, width*33+gap,
               prior[:,0], first[:,0], last[:,0], after[:,0], first[:,1], last[:,2],
               first[:,3], last[:,3], width*16+caps, first[:,4]*34+a, last[:,4]*33+gap,
               (after[:,0]*5+width)%4096, (prior[:,0]*3+first[:,4])%4096,
               (after[:,0]*3+last[:,4])%4096, (desc[splice+1,0]*5+width)%4096)
    return np.column_stack(columns) + OFFSETS


def design(indices):
    count, width = indices.shape
    return csr_matrix((np.ones(count*width, dtype=np.float64), indices.ravel(),
                       np.arange(0, (count+1)*width, width, dtype=np.int32)), shape=(count,DIM))


class PicturedSubjectWriter:
    def __init__(self, model_dir, arm):
        if arm not in ("literal", "first", "pointer"):
            raise ValueError(f"Unknown subject writer arm {arm!r}")
        self.arm = arm
        model_dir = Path(model_dir)
        parent = model_dir.parent / "visual_clause_split"
        with np.load(model_dir / "pointer.npz", allow_pickle=False) as state:
            self.weights = state["weights"]
            self.capitals = frozenset(bytes.fromhex(x) for x in state["capitals"].tolist())
            triggers = set(state["triggers"].tolist())
            expected = str(state["literal_model"])
            if int(state["schema"]) != 1 or self.weights.shape != (DIM,) or not np.isfinite(self.weights).all():
                raise ValueError("Invalid optical span scorer")
        archive = parent / "operations.zip"
        if sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected literal parent")
        self.literal = ClauseSplitter(parent, "literal")
        self.slots = set()
        with ZipFile(archive) as z:
            for key, action, _, _ in json.loads(z.read("operations.json"))["rules"]:
                opening = action[action.index(None)+1:]
                if (opening and isinstance(opening[0], str) and opening[0] in triggers
                        and all(not isinstance(item, dict) for item in action)):
                    self.slots.add(sha256(canonical([key,action]).encode()).hexdigest())

    def _scores(self, words, splice):
        indices = feature_indices([describe(w, self.capitals) for w in words], splice)
        return list(candidates(splice)), (design(indices) @ self.weights).tolist()

    def score_spans(self, image, splice):
        """Return all absolute half-open (start,end) pairs and raw, unnormalized learned logits.

        Order is ascending start and then ascending width. The pointer uses the first
        maximum. This method accepts any source boundary, regardless of the literal trigger.
        """
        return self._scores(optical_words(image), splice)

    def answer(self, image):
        groups, literal = self.literal.answer(image)
        splice = literal.get("splice")
        triggered = literal.get("operation") in self.slots
        meta = dict(arm=self.arm, triggered=triggered, splice=splice, selected_span=None,
                    source_words=literal["source_words"], literal_decision=literal)
        if not triggered or self.arm == "literal":
            return groups, meta
        words = optical_words(image)
        if self.arm == "first":
            start = max(0, splice-32)
            end = min(start+2, splice)
        else:
            spans, logits = self._scores(words, splice)
            start, end = spans[int(np.argmax(logits))]
        meta["selected_span"] = [start, end]
        return [groups[0], words[start:end] + groups[1][1:]], meta
