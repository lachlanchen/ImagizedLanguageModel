"""CPU lexical projection of the frozen open-gallery SealReader."""

from hashlib import sha256

import numpy as np

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader, dots


FIELDS = ("head", "gloss", "xu_id", "text", "ref", "visual_head")
ERROR = 2.0 ** -15


def _within_envelope(vectors, width):
    if vectors.dtype != np.float32 or vectors.shape[-1] != width:
        return False
    squared = np.einsum("...j,...j->...", vectors, vectors, dtype=np.float64, optimize=False)
    return bool(np.all(squared <= 1 + 1 / 64))


def approximate_scores(reader, fixed, embedding):
    optical = reader.fixed @ fixed
    learned = reader.embeddings @ embedding
    return 0.5 * (optical.astype(np.float64) + learned.astype(np.float64))


def possible_rows(scores, eligible):
    """Keep every native maximizer under the fixed two-sided error bound."""
    values = scores[eligible]
    floor = np.nextafter(values.max() - 2 * ERROR, -np.inf)
    return eligible[values >= floor]


def _dense_index(reader, fixed, embedding, eligible):
    # Keep the original physical layout and both full-width einsum calls.
    scores = 0.5 * (dots(reader.fixed, fixed) + dots(reader.embeddings, embedding))
    return int(eligible[np.argmax(scores[eligible])])


class LexicalLookup:
    """Rank the unchanged, authenticated reader on CPU using its stored row order."""

    @classmethod
    def load(cls, directory="models/seal_gloss_reader"):
        return cls(SealReader.load(directory))

    def __init__(self, reader):
        self.reader = reader
        self._gallery_ok = (_within_envelope(reader.fixed, 324)
                            and _within_envelope(reader.embeddings, 96))

    def _select(self, fixed, embedding, eligible):
        if not len(eligible):
            return None, "no_eligible", 0
        if (self._gallery_ok and _within_envelope(fixed, 324)
                and _within_envelope(embedding, 96)):
            scores = approximate_scores(self.reader, fixed, embedding)
            if np.isfinite(scores).all():
                possible = possible_rows(scores, eligible)
                if len(possible) == 1:
                    return int(possible[0]), "certified", 1
                return _dense_index(self.reader, fixed, embedding, eligible), "dense_ambiguous", len(possible)
        return _dense_index(self.reader, fixed, embedding, eligible), "dense_guard", len(eligible)

    def read_with_diagnostics(self, image):
        """Return the six lexical fields and a separate status/exclusion/search record."""
        mask = canonical(image)
        if not mask.any():
            return dict.fromkeys(FIELDS), dict(status="empty", excluded=0, route="empty", retained=0)
        address = sha256(mask.tobytes()).hexdigest()
        eligible = np.flatnonzero(self.reader.hashes != address)
        fixed, embedding = self.reader.query_vectors(mask)
        index, route, retained = self._select(fixed, embedding, eligible)
        record = dict.fromkeys(FIELDS)
        if index is not None:
            head = self.reader.rows[index]["head"]
            record = self.reader.record(head, index)
            del record["score"]
        return record, dict(status="read", excluded=len(self.reader.rows) - len(eligible),
                            route=route, retained=retained)

    def read(self, image):
        """Accept original PNG/JPEG bytes or a PIL image. Return the lexical record."""
        return self.read_with_diagnostics(image)[0]
