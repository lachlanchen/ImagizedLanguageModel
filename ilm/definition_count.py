"""A counted word-image language model with visible source addresses."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

from ilm import derivative_ink as ink


EOS, BASE, HEAD, NEXT, BOS = -1, -2, -3, -4, -5
FIRST_SLOT = -6
ESCAPE = 1 / 64
MODES = ("ordered", "bag", "plain")
START = ((BOS, BOS), None)


@lru_cache(maxsize=1)
def glyph_keys():
    atlas = ink.atlas("primary")
    letters = sorted(ink.ALPHABET[1:], key=lambda ch: atlas[ord(ch) - 32].tobytes())
    return {ch: i for i, ch in enumerate(letters)}, "".join(letters)


def key(word):
    letters = glyph_keys()[0]
    return bytes(letters[ch] for ch in word)


def spelling(word):
    letters = glyph_keys()[1]
    return "".join(letters[k] for k in word)


def target_words(png):
    return tuple(key(w) for w in ink.read_answer(png).split())


@dataclass(frozen=True)
class Page:
    head: bytes
    base: bytes
    affix: bytes
    gloss: tuple

    @classmethod
    def read(cls, png):
        fields = ink.read_source(png)
        for name in ("head", "base", "affix"):
            if len(fields[name].split()) != 1:
                raise ValueError(f"Expected one pictured word in the {name} row")
        return cls(*(key(fields[n]) for n in ("head", "base", "affix")),
                   tuple(key(w) for w in fields["base_gloss"].split()))


class Roles:
    def __init__(self, page, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown reading mode {mode}")
        self.head, self.base, self.affix = page.head, page.base, page.affix
        self.gloss = page.gloss if mode == "ordered" else tuple(sorted(page.gloss)) if mode == "bag" else ()
        self.positions = defaultdict(list)
        for i, word in enumerate(self.gloss):
            self.positions[word].append(i)

    def following(self, pointer):
        if pointer is not None and pointer + 1 < len(self.gloss):
            return pointer + 1
        return None

    def advance(self, state, word, vocabulary):
        history, pointer = state
        following = self.following(pointer)
        locations = self.positions.get(word, ())
        is_next = following is not None and self.gloss[following] == word
        if word == self.base:
            action = BASE
        elif word == self.head:
            action = HEAD
        elif is_next:
            action = NEXT
        elif locations:
            action = FIRST_SLOT - locations[0]
        else:
            # All new literal IDs lack fitted history counts.
            action = vocabulary.get(word, len(vocabulary))
        new_pointer = following if is_next else (locations[0] if locations else None)
        return (history[-1], action), new_pointer

    def aliases(self, word, pointer, vocabulary):
        if word is None:
            return [EOS]
        actions = []
        if word in vocabulary:
            actions.append(vocabulary[word])
        if word == self.base:
            actions.append(BASE)
        if word == self.head:
            actions.append(HEAD)
        if pointer is not None and pointer + 1 < len(self.gloss) and self.gloss[pointer + 1] == word:
            actions.append(NEXT)
        actions.extend(FIRST_SLOT - i for i in self.positions.get(word, ()))
        return actions


class Table:
    def __init__(self, counts):
        self.counts = counts
        self.total = sum(counts.values())
        self.slots = [(FIRST_SLOT - a, n) for a, n in counts.items() if a <= FIRST_SLOT]

    def invalid(self, length, has_next):
        return sum(n for i, n in self.slots if i >= length) + (0 if has_next else self.counts.get(NEXT, 0))


def interpolate(parts, table):
    if table is None:
        return parts
    denom = table.total + 8
    return [(t, weight * (8 / denom)) for t, weight in parts] + [(table, 1 / denom)]


class Model:
    def __init__(self, mode, words, glyph_counts, token_count, tables):
        if mode not in MODES:
            raise ValueError("Unknown count model")
        self.mode = mode
        self.words = tuple(words)
        self.vocabulary = {word: i for i, word in enumerate(words)}
        total = sum(glyph_counts)
        self.end = (token_count + 1) / (total + 2)
        self.glyph_logs = tuple(math.log2((n + 1) / (total + 94)) for n in glyph_counts)
        self.best_glyph = bytes([max(range(94), key=self.glyph_logs.__getitem__)])
        self.open_cache = {w: self.open_log(w) for w in self.words}
        self.tables = {k: Table(v) for k, v in tables.items()}

    def open_log(self, word):
        if not word:
            raise ValueError("The open word process requires nonblank ink")
        return (math.log2(self.end) + (len(word) - 1) * math.log2(1 - self.end)
                + sum(self.glyph_logs[j] for j in word))

    def weighted_tables(self, roles, history):
        root = self.tables[b"", ()]
        global_parts = [(root, 1 / root.total)]
        for suffix in (history[-1:], history):
            global_parts = interpolate(global_parts, self.tables.get((b"", suffix)))
        local = global_parts
        for suffix in ((), history[-1:], history):
            local = interpolate(local, self.tables.get((roles.affix, suffix)))
        combined = defaultdict(float)
        for table, weight in global_parts + local:
            combined[table] += 0.5 * weight
        return tuple(combined.items())

    def distribution(self, roles, state):
        history, pointer = state
        parts = self.weighted_tables(roles, history)
        following = roles.following(pointer)
        valid = sum(weight * (t.total - t.invalid(len(roles.gloss), following is not None))
                    for t, weight in parts)
        if not valid > 0:
            raise ValueError("No legal successor")
        return parts, (1 - ESCAPE) / valid

    def score_word(self, roles, state, word):
        parts, scale = self.distribution(roles, state)
        actions = roles.aliases(word, state[1], self.vocabulary)
        mass = scale * sum(weight * sum(t.counts.get(a, 0) for a in actions) for t, weight in parts)
        if word is None:
            return math.log2(mass)
        open_log = self.open_cache.get(word)
        if open_log is None:
            open_log = self.open_log(word)
        open_log += math.log2(ESCAPE)
        if not mass:
            return open_log
        counted_log = math.log2(mass)
        top, low = max(counted_log, open_log), min(counted_log, open_log)
        return top + math.log1p(2 ** (low - top)) / math.log(2)

    def score(self, page, words):
        roles = Roles(page, self.mode)
        state = START
        bits = 0.0
        for word in words:
            bits -= self.score_word(roles, state, word)
            state = roles.advance(state, word, self.vocabulary)
        return bits - self.score_word(roles, state, None)

    def choose(self, roles, state):
        parts, scale = self.distribution(roles, state)
        following = roles.following(state[1])
        addresses = {BASE: roles.base, HEAD: roles.head}
        addresses.update({FIRST_SLOT - i: w for i, w in enumerate(roles.gloss)})
        if following is not None:
            addresses[NEXT] = roles.gloss[following]
        scores = defaultdict(float)
        for table, weight in parts:
            for action, n in table.counts.items():
                if action >= 0:
                    word = self.words[action]
                elif action == EOS:
                    word = None
                elif action in addresses:
                    word = addresses[action]
                else:
                    continue
                scores[word] += weight * n
        scores.setdefault(self.best_glyph, 0)
        winner = None
        best = scores[None] * scale
        for word, count in scores.items():
            if word is None:
                continue
            logp = self.open_cache.get(word)
            if logp is None:
                logp = self.open_log(word)
            probability = count * scale + ESCAPE * 2 ** logp
            if probability > best or (probability == best and winner is not None and word < winner):
                best, winner = probability, word
        return winner

    def generate(self, page):
        roles = Roles(page, self.mode)
        state, output = START, []
        for _ in range(48):
            word = self.choose(roles, state)
            if word is None:
                break
            output.append(word)
            state = roles.advance(state, word, self.vocabulary)
        stop = "cap" if len(output) == 48 else ("eos" if output else "empty")
        text = " ".join(map(spelling, output))
        return dict(text=text, stop=stop, length=len(output), png=ink.answer(text))

    def predict(self, png):
        return self.generate(Page.read(png))

    @classmethod
    def load(cls, directory, mode="ordered"):
        directory = Path(directory)
        receipt = json.loads((directory / "fit.json").read_bytes())
        name = mode + ".json.gz"
        if name not in receipt["files"] or mode not in MODES:
            raise ValueError("Missing fitted mode")
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() != receipt["files"][name]:
            raise ValueError("Changed fitted table")
        state = json.loads(gzip.decompress(raw))
        tables = {(bytes.fromhex(a), tuple(h)): dict(c) for a,h,c in state["tables"]}
        return cls(mode, [bytes.fromhex(w) for w in state["words"]], state["glyph_counts"],
                   state["token_count"], tables)


class Trainer:
    def __init__(self):
        self.words = {}
        self.glyph_counts = [0] * 94
        self.token_count = 0
        self.tables = {mode: defaultdict(Counter) for mode in MODES}

    def observe(self, page, words):
        for w in words:
            if w not in self.words:
                self.words[w] = len(self.words)
            for j in w:
                self.glyph_counts[j] += 1
        self.token_count += len(words)
        for mode, tables in self.tables.items():
            roles = Roles(page, mode)
            state = START
            for w in (*words, None):
                history = state[0]
                if w is None:
                    action = EOS
                else:
                    state = roles.advance(state, w, self.words)
                    action = state[0][-1]
                for suffix in ((), history[-1:], history):
                    tables[b"", suffix][action] += 1
                    tables[roles.affix, suffix][action] += 1

    def pack(self, mode):
        tables = [[a.hex(), h, sorted(c.items())] for (a, h), c in sorted(self.tables[mode].items())]
        state = dict(words=[w.hex() for w in self.words], token_count=self.token_count,
                     glyph_counts=self.glyph_counts, tables=tables)
        return gzip.compress(json.dumps(state, separators=(",", ":")).encode(), compresslevel=6, mtime=0)
