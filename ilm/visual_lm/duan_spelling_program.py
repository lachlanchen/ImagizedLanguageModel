"""Optical programs learned from paired lemma, field and commentary tile sequences."""

from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import math

from ilm.visual_lm.duan_page import tile_key
from ilm.visual_lm.duan_writer import features


def induce(note, field):
    note, field = tuple(note), tuple(field)
    if len(field) not in (0, 2) or not 1 <= len(note) <= 256:
        raise ValueError("Invalid training note or spelling field")
    program = []
    i = 0
    while i < len(note):
        if field and note[i : i + 2] == field:
            program.append(None)
            i += 2
        else:
            program.append(note[i])
            i += 1
    return tuple(program)


def program_hash(program):
    instructions = ["F" if k is None else "L" + k for k in program]
    return sha256("\n".join(instructions + ["E"]).encode("ascii")).hexdigest()


class ProgramWriter:
    def __init__(self, links, palette):
        program_ids, lemma_ids = {}, {}
        self.frequencies = Counter()
        self.on_lemma = defaultdict(Counter)
        self.on_ending = defaultdict(Counter)
        pairs = defaultdict(Counter)
        self.postings = defaultdict(list)
        target_tiles = set()
        for lemma, field, note in links:
            lemma, field, note = tuple(lemma), tuple(field), tuple(note)
            if not lemma:
                raise ValueError("Empty training lemma")
            prog = induce(note, field)
            p = program_ids.setdefault(prog, len(program_ids))
            i = lemma_ids.setdefault(lemma, len(lemma_ids))
            self.frequencies[p] += 1
            self.on_lemma[i][p] += 1
            if field:
                self.on_ending[field[1]][p] += 1
            if None in prog:
                pairs[p][field] += 1
            target_tiles.update(note)
        if not program_ids:
            raise ValueError("Empty training corpus")
        self.programs = list(program_ids)
        self.hashes = tuple(map(program_hash, self.programs))
        self.lemmata = list(lemma_ids)
        for lemma, i in lemma_ids.items():
            for order, counts in enumerate(features(lemma)):
                norm = math.sqrt(sum(c * c for c in counts.values()))
                for key, count in counts.items():
                    self.postings[order, key].append((i, count / norm))
        self.fallback = {
            p: max(counts, key=counts.__getitem__) for p, counts in pairs.items()
        }
        self.total = self.frequencies.total()
        self.global_best = min(
            self.frequencies, key=lambda p: (-self.frequencies[p], p)
        )
        self.palette = {key: palette[key] for key in sorted(target_tiles)}
        if any(tile_key(raw) != k for k, raw in self.palette.items()):
            raise ValueError("Training tile address mismatch")

    def neighbours(self, lemma):
        sims = Counter()
        for order, counts in enumerate(features(lemma)):
            norm = math.sqrt(sum(c * c for c in counts.values()))
            for k, c in counts.items():
                for i, weight in self.postings.get((order, k), ()):
                    sims[i] += 0.5 * (c / norm) * weight
        return heapq.nsmallest(8, sims, key=lambda i: (-sims[i], i))

    def select(self, lemma, field, rule):
        if len(field) not in (0, 2) or not lemma:
            raise ValueError("Invalid pictured inputs")
        if rule == "global":
            return self.global_best, self.frequencies[self.global_best], self.total
        if rule not in ("learned", "lemma_only"):
            raise ValueError("Unknown program selection rule")
        local = Counter()
        for i in self.neighbours(lemma):
            local.update(self.on_lemma[i])
        local_den = (local.total() + 4) * self.total
        conditional = (
            self.on_ending.get(field[1], {}) if field and rule == "learned" else {}
        )
        n = sum(conditional.values())

        # Exact integer comparisons for (L + (C_ending + 16 L)/(n + 16))/2.
        def numerator(p):
            lemma_num = local[p] * self.total + 4 * self.frequencies[p]
            return (n + 32) * lemma_num + conditional.get(p, 0) * local_den

        # Unrepresented programs retain their global frequency order.
        supported = set(local) | set(conditional) | {self.global_best}
        p = min(supported, key=lambda j: (-numerator(j), j))
        return p, numerator(p), 2 * (n + 16) * local_den

    def execute(self, index, field):
        if len(field) not in (0, 2):
            raise ValueError("Invalid execution field")
        out, positions = [], []
        for k in self.programs[index]:
            if k is None:
                positions.append(len(out))
                out.extend(field if field else self.fallback[index])
            else:
                out.append(k)
        mode = ("copied" if field else "fallback") if positions else "literal"
        return out, positions, mode
