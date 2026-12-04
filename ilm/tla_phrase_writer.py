"""Compose native German word images along witnessed Egyptian source spans."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys

from ilm.tla_contextual_reader import Reader, decode, encoded, file_sha, form_key

ROOT = Path(__file__).resolve().parents[1]
MODES = ("context", "ink", "nearest")
BOS, EOS = -2, -1


@lru_cache(maxsize=1)
def optical():
    # The historical package initializer imports Torch. Its native optical
    # retriever is standalone and loads with only NumPy, SciPy and Pillow.
    path = Path(__file__).parent / "visual_lm/tla_analogical_writer.py"
    spec = importlib.util.spec_from_file_location("_ilm_native_tla_retrieval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source_words(png, reader=None):
    if reader is None:
        result = []
        for slot, start, end, keys in decode(png):
            form = form_key(keys)
            result.append(
                dict(word=slot, start=start, end=end, form_sha256=form, key="i:" + form)
            )
        return result
    result = []
    for record in reader.predict(png, "context")["words"]:
        word = {name: record[name] for name in ("word", "start", "end", "form_sha256")}
        if record["status"] == "unknown_form":
            word["key"] = "i:" + word["form_sha256"]
        else:
            fields = record["predicted"]
            word["key"] = (
                "g:"
                + encoded(
                    [fields[k] for k in ("lemma_id", "upos", "grammatical_gloss")]
                ).decode()
            )
        result.append(word)
    return result


class LanguageCounts:
    def __init__(self, targets, vocabulary_size):
        self.unigram = Counter()
        self.histories = defaultdict(Counter)
        for sentence in targets:
            previous = BOS
            for word in (*sentence, EOS):
                self.unigram[word] += 1
                self.histories[previous][word] += 1
                previous = word
        self.totals = {p: counter.total() for p, counter in self.histories.items()}
        self.denominator = self.unigram.total() + vocabulary_size + 1

    def transition(self, previous, word):
        prior = (self.unigram[word] + 1) / self.denominator
        count = self.histories.get(previous, {}).get(word, 0)
        ratio = (count / prior + 8) / (self.totals.get(previous, 0) + 8)
        return 0.35 * max(-3, min(3, math.log(ratio)))


class Arm:
    def __init__(self, payload):
        self.ids = {k: i for i, k in enumerate(payload["vocabulary"])}
        self.edges = {
            tuple(s): (total, entries) for s, total, entries in payload["table"]
        }
        self.anchors = payload["anchors"]


class PhraseWriter:
    def __init__(self, shared, arms, reader, nearest):
        self.arms = {mode: Arm(payload) for mode, payload in arms.items()}
        self.reader = reader
        self.nearest = nearest
        self.palette = {
            nearest.native_keys[k]: blob for k, blob in nearest.palette.items()
        }
        self.target_words = tuple(map(tuple, shared.get("target_words", [])))
        self.rows = shared.get("rows", [])
        self.language = (
            LanguageCounts(shared["targets"], len(self.target_words))
            if shared
            else None
        )

    @classmethod
    def load(cls, directory, modes=None):
        directory = Path(directory)
        modes = set(MODES if modes is None else modes)
        if not modes or modes - set(MODES):
            raise ValueError("Invalid serving modes")
        receipt = json.loads((directory / "fit.json").read_bytes())

        def payload(mode):
            name = mode + ".json.gz"
            path = directory / name
            if file_sha(path) != receipt["files"][name]:
                raise ValueError("Incorrect model digest: " + name)
            with gzip.open(path, "rb") as stream:
                return json.load(stream)

        # The three model directories can be deployed side by side.
        def dependency(name, filenames):
            path = directory.parent / name
            if not path.is_dir():
                path = ROOT / "models" / name
            for filename in filenames:
                binding = f"models/{name}/{filename}"
                if file_sha(path / filename) != receipt["bindings"][binding]:
                    raise ValueError("Incorrect dependency: " + binding)
            return path

        nearest = optical().EgyptianWriter.load(
            dependency(
                "tla_analogical_writer",
                ["bank.json.gz", "source_index.npz", "german_ink.bin.gz", "fit.json"],
            )
        )
        reader = None
        if "context" in modes:
            reader = Reader.load(
                dependency("tla_contextual_reader", ["reader.json.gz", "fit.json"])
            )
        arms = {m: payload(m) for m in sorted(modes - {"nearest"})}
        return cls(payload("shared") if arms else {}, arms, reader, nearest)

    def expand(self, target_ids):
        return tuple(self.target_words[i] for i in target_ids)

    def verbatim_train(self, sequence):
        words = tuple(
            tuple(self.nearest.indices.get(k, -2) for k in w) for w in sequence
        )
        return words in self.nearest.train_outputs

    def lattice(self, png, mode="context"):
        arm = self.arms[mode]
        words = source_words(png, self.reader if mode == "context" else None)
        keys = [arm.ids.get(w["key"], -1) for w in words]
        edges = [[] for _ in keys]
        for start in range(len(keys)):
            for end in range(start + 1, min(start + 3, len(keys)) + 1):
                entry = arm.edges.get(tuple(keys[start:end]))
                if entry is None:
                    continue
                total, surfaces = entry
                for ids, count, address in surfaces:
                    row, src, stop, lo, hi, kind = address
                    row_id, component, forms = self.rows[row]
                    anchors = arm.anchors[row]
                    witness = dict(
                        id=row_id,
                        component=component,
                        forms=forms[src:stop],
                        source=[src, stop],
                        target=[lo, hi],
                        kind=kind,
                        links=[[anchors[j], j] for j in range(lo, hi)],
                    )
                    edges[start].append(
                        dict(
                            start=start,
                            end=end,
                            target_ids=ids,
                            count=count,
                            total=total,
                            logprob=math.log(count / total),
                            witness=witness,
                        )
                    )
        can_finish = [False] * len(keys) + [True]
        for i in range(len(keys) - 1, -1, -1):
            can_finish[i] = any(can_finish[e["end"]] for e in edges[i])
        return dict(
            words=words, edges=edges, can_finish=can_finish, complete=can_finish[0]
        )

    def best(self, graph):
        edges = graph["edges"]
        states = [dict() for _ in range(len(edges) + 1)]
        states[0][()] = (0.0, ())
        for i, options in enumerate(edges):
            for prefix, (score, path) in sorted(states[i].items(), key=beam_rank)[:32]:
                for index, edge in enumerate(options):
                    end = edge["end"]
                    if not graph["can_finish"][end]:
                        continue
                    ids = tuple(edge["target_ids"])
                    previous = prefix[-1] if prefix else BOS
                    value = score + edge["logprob"] - 0.65
                    for word in ids:
                        value += self.language.transition(previous, word)
                        previous = word
                    if end == len(edges):
                        value += self.language.transition(previous, EOS)
                    output = prefix + ids
                    choices = path + ((i, index),)
                    old = states[end].get(output)
                    if old is None or (-value, choices) < (-old[0], old[1]):
                        states[end][output] = (value, choices)
            states[i].clear()
        output, (score, path) = min(states[-1].items(), key=beam_rank)
        return output, score, [edges[i][j] for i, j in path]

    def predict(self, png, mode="context"):
        if mode not in MODES:
            raise ValueError("Invalid phrase writer mode")
        graph = None if mode == "nearest" else self.lattice(png, mode)
        words = source_words(png) if graph is None else graph["words"]
        trace = dict(
            words=words,
            segments=[],
            training_id=None,
            score=None,
            complete=None if graph is None else graph["complete"],
            unknown_positions=[],
        )
        if graph is not None:
            trace["unknown_positions"] = [
                i
                for i, opts in enumerate(graph["edges"])
                if not any(e["end"] == i + 1 for e in opts)
            ]
            # Forward reachable dead ends distinguish an actual coverage gap
            # from isolated absent singletons covered by multiword edges.
            reachable = {0}
            for i, opts in enumerate(graph["edges"]):
                if i in reachable:
                    reachable.update(e["end"] for e in opts)
            trace["dead_ends"] = sorted(
                i for i in reachable if i < len(words) and not graph["edges"][i]
            )
        if not words:
            status, sequence = "empty_source", ()
        elif graph is None or not graph["complete"]:
            old = self.nearest
            original = optical().read_words(png)
            cells = optical().flatten(
                tuple(tuple(old.indices.get(k, -2) for k in w) for w in original)
            )
            row, score = old.select(cells)
            sequence = old.expand(row.target)
            status = "nearest" if graph is None else "fallback_nearest"
            trace.update(training_id=row.id, retrieval_score=float(score))
        else:
            ids, trace["score"], path = self.best(graph)
            sequence = self.expand(ids)
            status = "phrase" if any(sequence) else "all_deleted"
            offset = 0
            for edge in path:
                end = offset + len(edge["target_ids"])
                trace["segments"].append(dict(edge, out_start=offset, out_end=end))
                offset = end
        if not any(sequence):
            sequence = ()
        return dict(
            png=optical().render(sequence, self.palette),
            sequence=sequence,
            length=sum(map(len, sequence)) + max(0, len(sequence) - 1),
            stop="eos" if sequence else "empty",
            status=status,
            trace=trace,
            verbatim_train=self.verbatim_train(sequence),
        )


def beam_rank(item):
    prefix, (score, path) = item
    return -score, prefix, path
