"""Contextual reading of a native, word-spaced Egyptian sign strip."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
import math
from pathlib import Path

from PIL import Image, ImageOps

FIELDS = ("lemma_id", "transliteration", "upos", "grammatical_gloss")
MODES = ("context", "focal", "majority")
OFFSETS = (-2, -1, 1, 2)
FORMAT = "tla-contextual-reading-v1"
WHITE = bytes(1024)


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    for part in iter(lambda: stream.read(1 << 20), b""):
        digest.update(part)
    return digest.hexdigest()


def decode(png):
    """Return nonempty words with original slot and half-open cell offsets."""
    with Image.open(BytesIO(png)) as image:
        if image.format != "PNG" or image.mode != "L" or image.height != 32:
            raise ValueError("Expected a native 32-high grayscale PNG")
        if image.width == 1 and image.getextrema() == (255, 255):
            return []
        if image.width % 32:
            raise ValueError("Incomplete native tile")
        ink = ImageOps.invert(image)
    locations = []
    slot = 0
    keys = []
    for cell in range(ink.width // 32):
        raw = ink.crop((32 * cell, 0, 32 * (cell + 1), 32)).tobytes()
        if raw != WHITE:
            keys.append(sha256(raw).hexdigest())
            continue
        if keys:
            locations.append((slot, cell - len(keys), cell, tuple(keys)))
            keys.clear()
        slot += 1
    if keys:
        end = ink.width // 32
        locations.append((slot, end - len(keys), end, tuple(keys)))
    return locations


def form_key(keys):
    return sha256(encoded(keys)).hexdigest()


def feature_groups(words, forms, position):
    keys = words[position]
    focal = {"s:" + key for key in keys}
    focal.update("b:" + left + right for left, right in zip(keys, keys[1:]))
    yield sorted(focal)
    for offset in OFFSETS:
        neighbor = position + offset
        prefix = str(offset) + ":"
        if 0 <= neighbor < len(words):
            other = words[neighbor]
            yield (
                prefix + "w:" + forms[neighbor],
                prefix + "i:" + other[0],
                prefix + "f:" + other[-1],
            )
        else:
            yield (prefix + "boundary",)


def fit(lines, dictionary):
    """Single pass over split-isolated labeled lines (or in-memory fixtures)."""
    analyses = {}
    frequencies = Counter()
    lemma_counts = Counter()
    focal_forms = defaultdict(dict)
    features = {}
    rows = set()
    components = set()
    for line in lines:
        if line.id in rows:
            raise ValueError("Duplicate FIT line")
        rows.add(line.id)
        components.add(line.component)
        places = decode(line.png)
        if len(places) != len(line.words):
            raise ValueError("Annotation count disagrees with the native PNG")
        words = [place[3] for place in places]
        forms = [form_key(keys) for keys in words]
        for pos, (place, annotation) in enumerate(zip(places, line.words, strict=True)):
            if (pos, *place) != (
                annotation.position,
                annotation.word,
                annotation.start,
                annotation.end,
                tuple(annotation.keys),
            ):
                raise ValueError("Annotation disagrees with its native address")
            analysis = tuple(getattr(annotation, field) for field in FIELDS)
            if not all(isinstance(v, str) and v for v in analysis):
                raise ValueError("Incomplete FIT analysis")
            idx = analyses.setdefault(analysis, str(len(analyses)))
            lemma = analysis[0]
            frequencies[idx] += 1
            lemma_counts[lemma] += 1
            table = focal_forms[forms[pos]]
            if idx not in table:
                table[idx] = [
                    0,
                    dict(
                        id=line.id,
                        component=line.component,
                        position=pos,
                        word=place[0],
                        start=place[1],
                        end=place[2],
                    ),
                ]
            table[idx][0] += 1
            for group in feature_groups(words, forms, pos):
                for feature in group:
                    if feature not in features:
                        features[feature] = [0, Counter(), Counter()]
                    record = features[feature]
                    record[0] += 1
                    record[1][idx] += 1
                    record[2][lemma] += 1
    if not analyses:
        raise ValueError("Empty FIT inventory")
    # The dictionary supplies readings only for IDs already learned from the FIT rows.
    return Reader(
        dict(
            format=FORMAT,
            rows=len(rows),
            components=len(components),
            total=frequencies.total(),
            analyses=list(analyses),
            frequencies=frequencies,
            lemma_counts=lemma_counts,
            forms=focal_forms,
            features=features,
            dictionary={k: dictionary[k] for k in lemma_counts if k in dictionary},
        )
    )


class Reader:
    def __init__(self, state):
        if state["format"] != FORMAT:
            raise ValueError("Unknown reader format")
        self.state = state

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "reader.json.gz"
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream, gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", compresslevel=6, mtime=0
        ) as gz:
            gz.write(encoded(self.state))
        temp.replace(path)
        return path

    @classmethod
    def load(cls, directory):
        path = Path(directory) / "reader.json.gz"
        receipt = Path(directory) / "fit.json"
        if (
            receipt.exists()
            and file_sha(path) != json.loads(receipt.read_bytes())["files"][path.name]
        ):
            raise ValueError("Reader state digest disagrees with fit receipt")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return cls(json.load(stream))

    def evidence(self, idx, lemma, group):
        terms = []
        for name in group:
            counts = self.state["features"].get(name)
            if counts is None:
                continue
            p = counts[0] / self.state["total"]
            tuple_ratio = (counts[1].get(idx, 0) + 16 * p) / (
                (self.state["frequencies"][idx] + 16) * p
            )
            lemma_ratio = (counts[2].get(lemma, 0) + 16 * p) / (
                (self.state["lemma_counts"][lemma] + 16) * p
            )
            terms.append((math.log(tuple_ratio) + math.log(lemma_ratio)) / 2)
        return math.fsum(terms) / len(group)

    def predict(self, png_bytes, mode="context"):
        if mode not in MODES:
            raise ValueError(f"Unknown reader mode {mode}")
        places = decode(png_bytes)
        words = [place[3] for place in places]
        forms = [form_key(keys) for keys in words]
        predictions = []
        for pos, (slot, start, end, _) in enumerate(places):
            form = forms[pos]
            priors = self.state["forms"].get(form, {})
            groups = list(feature_groups(words, forms, pos))
            record = dict(
                position=pos,
                word=slot,
                start=start,
                end=end,
                form_sha256=form,
                status="ok" if priors else "unknown_form",
                joint_map=None,
                predicted=dict.fromkeys(FIELDS),
                candidates=[],
                marginals={field: [] for field in FIELDS},
                dictionary=None,
            )
            if priors:
                self.rank(record, priors, groups, mode)
            predictions.append(record)
        return dict(
            mode=mode, source_sha256=sha256(png_bytes).hexdigest(), words=predictions
        )

    def rank(self, record, priors, groups, mode):
        candidates = record["candidates"]
        total = sum(count for count, _ in priors.values())
        scores = []
        groups_used = {"context": groups, "focal": groups[:1], "majority": ()}[mode]
        for idx, (count, address) in priors.items():
            analysis = list(self.state["analyses"][int(idx)])
            score = math.log(count) + math.fsum(
                self.evidence(idx, analysis[0], group) for group in groups_used
            )
            candidates.append(
                dict(
                    analysis=analysis, count=count, prior=count / total, address=address
                )
            )
            scores.append(score)
        maximum = max(scores)
        weights = [math.exp(s - maximum) for s in scores]
        normalizer = math.fsum(weights)
        for c, w in zip(candidates, weights, strict=True):
            # Direct normalization preserves integer-count ties under marginalization.
            c["p"] = c["prior"] if mode == "majority" else w / normalizer
        candidates.sort(key=lambda c: (-c["p"], c["analysis"]))
        record["joint_map"] = candidates[0]["analysis"]
        for column, field in enumerate(FIELDS):
            values = defaultdict(list)
            for c in candidates:
                values[c["analysis"][column]].append(
                    c["count"] if mode == "majority" else c["p"]
                )
            marginal = [
                [v, math.fsum(terms) / (total if mode == "majority" else 1)]
                for v, terms in values.items()
            ]
            marginal.sort(key=lambda it: (-it[1], it[0]))
            record["marginals"][field] = marginal
            record["predicted"][field] = marginal[0][0]
        record["dictionary"] = self.state["dictionary"].get(
            record["predicted"]["lemma_id"]
        )
