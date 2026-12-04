"""Mix fitted canvas word probabilities with a normalized native spelling law."""

from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm.indexed_count_canvas import IndexedModel
from ilm.masked_count_definition import MAX_WORDS, MODES

MODELS = Path(__file__).resolve().parents[1] / "models"
CANVAS = MODELS / "masked_count_definition"
PRIOR = MODELS / "open_count_canvas/spelling.json"
CANVAS_FIT_SHA = "e40e724e6c20a3bfff71883178d36e477d502172f1d47dec480ebba9147418f5"
PRIOR_SHA = "923f36e6ab4a6ace0a8f139bbbc0f280dc3d07aadb42d8fb2be4fa8c0c964784"
ESCAPE = native.ESCAPE


class Spelling:
    """Nonempty geometric length followed by independent pictured glyph draws."""

    def __init__(self, glyph_counts, token_count):
        if (
            len(glyph_counts) != 94
            or any(not isinstance(n, int) or n < 0 for n in glyph_counts)
            or not isinstance(token_count, int)
            or not 0 < token_count <= sum(glyph_counts)
        ):
            raise ValueError("Invalid native spelling counts")
        total = sum(glyph_counts)
        self.end = (token_count + 1) / (total + 2)
        self.glyphs = np.asarray([n + 1 for n in glyph_counts], dtype=np.float64) / (
            total + 94
        )
        self.glyph_logs = tuple(math.log2(p) for p in self.glyphs)
        self.log_end = math.log2(self.end)
        self.log_continue = math.log2(1 - self.end)
        self.best = bytes([int(np.argmax(self.glyphs))])

    def log2prob(self, word):
        if not isinstance(word, bytes) or not word or max(word) >= 94:
            raise ValueError(
                "Expected one nonempty native word of glyph indices 0 through 93"
            )
        return (
            self.log_end
            + (len(word) - 1) * self.log_continue
            + sum(self.glyph_logs[k] for k in word)
        )

    def sample(self, rng):
        n = rng.geometric(self.end)
        return rng.choice(94, size=n, p=self.glyphs).astype(np.uint8).tobytes()


class Law:
    """One slot's full distribution, including words outside the finite table."""

    def __init__(self, session, closed):
        self.session = session
        self.closed = closed

    def mode(self):
        session = self.session
        masses = (1 - ESCAPE) * self.closed + session.open_masses
        index = int(np.argmax(masses))
        word = session.closed.surfaces[index]
        mass = float(masses[index])
        # The best pure-spelling candidate has length one. Any extension
        # multiplies its mass by a strictly subunit continuation and glyph law.
        best = session.spelling.best
        if best not in session.closed.index:
            other = session.best_mass
            if other > mass or (other == mass and best < word):
                return best, other
        return word, mass

    def log2prob(self, word):
        escape_log = math.log2(ESCAPE) + self.session.spelling.log2prob(word)
        k = self.session.closed.index.get(word)
        if k is None or self.closed[k] == 0:
            return escape_log
        closed_log = math.log2((1 - ESCAPE) * self.closed[k])
        return float(np.logaddexp2(closed_log, escape_log))

    def sample(self, rng):
        if rng.random() < ESCAPE:
            return self.session.spelling.sample(rng)
        k = rng.choice(len(self.closed), p=self.closed)
        return self.session.closed.surfaces[k]


class Session:
    def __init__(self, model, png):
        self.closed = model.closed.session(png)
        self.spelling = model.spelling
        self.best_mass = ESCAPE * 2 ** self.spelling.log2prob(self.spelling.best)
        self.open_masses = np.empty(len(self.closed.surfaces), dtype=np.float64)
        # Copy and literal action aliases have already been pooled into surfaces.
        # The spelling contribution enters exactly once per physical word.
        size = len(model.literal_masses)
        self.open_masses[self.closed.action_to_word[:size]] = model.literal_masses
        for word in self.closed.copies:
            if word not in model.closed.literals:
                self.open_masses[self.closed.index[word]] = (
                    ESCAPE * 2 ** self.spelling.log2prob(word)
                )
        self.confidences = {}

    def lengths(self):
        return self.closed.lengths()

    def posterior(self, canvas, j):
        return Law(self, self.closed.posterior(canvas, j))

    def confidence(self, canvas, j):
        key = (len(canvas), j, *self.closed.neighbours(canvas, j))
        if key not in self.confidences:
            self.confidences[key] = self.posterior(canvas, j).mode()[1]
        return self.confidences[key]

    def select(self, canvas, mode):
        blanks = [j for j, w in enumerate(canvas) if w is None]
        if not blanks or mode not in MODES or not 1 <= len(canvas) <= MAX_WORDS:
            raise ValueError("Expected an unfinished canvas and a known reveal mode")
        j = (
            blanks[0]
            if mode == "left"
            else max(blanks, key=lambda k: self.confidence(canvas, k))
        )
        return j, self.posterior(canvas, j)


class Model:
    def __init__(self, closed, spelling):
        self.closed = closed
        self.spelling = spelling
        self.literal_masses = np.asarray(
            [ESCAPE * 2 ** spelling.log2prob(w) for w in closed.words], dtype=np.float64
        )

    @classmethod
    def load(cls, canvas_dir=CANVAS, prior_path=PRIOR):
        if (
            sha256((Path(canvas_dir) / "fit.json").read_bytes()).hexdigest()
            != CANVAS_FIT_SHA
        ):
            raise ValueError("Canvas fit differs from the registered state")
        raw = Path(prior_path).read_bytes()
        if sha256(raw).hexdigest() != PRIOR_SHA:
            raise ValueError("Spelling counts differ from the released projection")
        prior = json.loads(raw)
        return cls(
            IndexedModel.load(canvas_dir),
            Spelling(prior["glyph_counts"], prior["token_count"]),
        )

    def session(self, png):
        return Session(self, png)

    def _generate(self, png, mode, rng):
        session = self.session(png)
        lengths = session.lengths()
        k = int(
            np.argmax(lengths) if rng is None else rng.choice(len(lengths), p=lengths)
        )
        length = k + 1
        canvas = [None] * length
        trace = []
        for _ in range(length):
            j, law = session.select(canvas, mode)
            if rng is None:
                word, probability = law.mode()
            else:
                word = law.sample(rng)
                probability = 2 ** law.log2prob(word)
            canvas[j] = word
            trace.append(dict(position=j, key=word.hex(), probability=probability))
        text = " ".join(native.spelling(w) for w in canvas)
        return dict(
            png=ink.answer(text),
            text=text,
            length=length,
            planned_length=length,
            length_probability=float(lengths[k]),
            stop="length_complete",
            trace=trace,
        )

    def predict(self, png, mode="infill"):
        return self._generate(png, mode, None)

    def sample(self, png, mode, seed):
        return self._generate(png, mode, np.random.Generator(np.random.PCG64(seed)))

    def score(self, png, words, mode="infill"):
        """Bits for the supplied native words and their length under the reveal law."""
        session = self.session(png)
        if not 1 <= len(words) <= MAX_WORDS:
            return math.inf
        length_prob = session.lengths()[len(words) - 1]
        if length_prob == 0:
            return math.inf
        bits = -math.log2(length_prob)
        canvas = [None] * len(words)
        for _ in range(len(words)):
            j, law = session.select(canvas, mode)
            bits -= law.log2prob(words[j])
            canvas[j] = words[j]
        return bits
