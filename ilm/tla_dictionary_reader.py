"""Read an Egyptian word image using fitted readings and addressed dictionary spellings."""

from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from ilm.tla_contextual_reader import decode, encoded, file_sha, form_key
from ilm.tla_open_spelling import OpenReader


def label_permutation(labels):
    order = sorted(
        set(labels),
        key=lambda label: (
            sha256(encoded(["tla-dictionary-permutation-v1", label])).digest(),
            label,
        ),
    )
    if len(order) < 2:
        raise ValueError("The matched control needs at least two distinct lemma IDs")
    return dict(zip(order, order[1:] + order[:1], strict=True))


class DictionaryReader:
    def __init__(self, baseline, entries):
        self.baseline = baseline
        by_form = defaultdict(list)
        for record in entries:
            by_form[tuple(record["keys"])].append(record["entry"])
        self.surface_forms = tuple(sorted(by_form))
        self.entries = tuple(by_form[form] for form in self.surface_forms)
        self.form_lemmas = tuple(
            tuple(sorted({w["lemma_id"] for w in records})) for records in self.entries
        )
        self.permutation = label_permutation(
            label for forms in self.form_lemmas for label in forms
        )
        self.index = {w: i for i, w in enumerate(self.surface_forms)}
        self.signs = {
            k: i
            for i, k in enumerate(sorted({k for w in self.surface_forms for k in w}))
        }
        self.sequences = [tuple(self.signs[k] for k in w) for w in self.surface_forms]

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "fit.json").read_bytes())
        base = directory.parent / "tla_open_spelling_reader"
        if file_sha(base / "fit.json") != metadata["baseline_sha256"]:
            raise ValueError("Different fitted reading model")
        path = directory / "dictionary.json.gz"
        if file_sha(path) != metadata["files"][path.name]:
            raise ValueError("Different dictionary index")
        with gzip.open(path, "rb") as f:
            entries = json.load(f)
        instance = cls(OpenReader.load(base), entries)
        path = directory / "tiles.bin.gz"
        if file_sha(path) != metadata["files"][path.name]:
            raise ValueError("Different dictionary pictures")
        with gzip.open(path, "rb") as f:
            instance.palette = {}
            for key in sorted(instance.signs):
                tile = f.read(1024)
                if len(tile) != 1024 or sha256(tile).hexdigest() != key:
                    raise ValueError("Invalid dictionary tile")
                instance.palette[key] = tile
            if f.read(1):
                raise ValueError("Unaddressed dictionary tiles")
        return instance

    def dictionary_png(self, index):
        tiles = [
            np.frombuffer(self.palette[k], np.uint8).reshape(32, 32)
            for k in self.surface_forms[index]
        ]
        out = BytesIO()
        Image.fromarray(255 - np.hstack(tiles)).save(out, format="PNG")
        return out.getvalue()

    def lookup(self, keys, train_distance):
        """Return all equally nearest dictionary forms strictly closer than training."""
        if train_distance < 1:
            return None, ()
        exact = self.index.get(tuple(keys))
        if exact is not None:
            return 0, (exact,)
        if train_distance == 1:
            return None, ()
        # Every new sign is unequal to every dictionary sign. Only query-to-bank
        # comparisons enter this edit distance.
        query = tuple(self.signs.get(k, -1) for k in keys)
        distances = process.cdist(
            [query],
            self.sequences,
            scorer=Levenshtein.distance,
            score_cutoff=train_distance - 1,
            dtype=np.int32,
            workers=1,
        )[0]
        minimum = int(distances.min())
        if minimum >= train_distance:
            return None, ()
        return minimum, tuple(int(i) for i in np.flatnonzero(distances == minimum))

    def predict(self, png):
        baseline = self.baseline.predict(png, mode="nearest")
        outputs = []
        for word, (slot, start, end, keys) in zip(
            baseline["words"], decode(png), strict=True
        ):
            if (slot, start, end, form_key(keys)) != (
                word["word"],
                word["start"],
                word["end"],
                word["form_sha256"],
            ):
                raise ValueError("Word and glyph addresses differ")
            old = word["predicted"]["lemma_id"]
            known = word["status"] != "open_spelling"
            train_distance = 0 if known else word["evidence"]["nearest"]["distance"]
            distance, indices = self.lookup(keys, train_distance)
            labels = sorted({label for i in indices for label in self.form_lemmas[i]})
            used = len(labels) == 1
            full = labels[0] if used else old
            outputs.append(
                dict(
                    position=word["position"],
                    word=slot,
                    start=start,
                    end=end,
                    form_sha256=word["form_sha256"],
                    known=known,
                    baseline=old,
                    full=full,
                    exact=full if distance == 0 else old,
                    shuffled=self.permutation[full] if used else old,
                    train_distance=train_distance,
                    dictionary_distance=distance,
                    tied_forms=len(indices),
                    tied_lemmas=labels,
                    witness_indices=list(indices),
                    baseline_record=word,
                )
            )
        return dict(source_sha256=baseline["source_sha256"], words=outputs)
