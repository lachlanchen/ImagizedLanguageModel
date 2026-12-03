"""Optical nearest-neighbour, anchor-prototype and definition-frame writer."""

from collections import Counter
from hashlib import sha256
from io import BytesIO

import joblib
import numpy as np
from PIL import Image
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize


def read_png(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.format != "PNG" or im.mode != "L" or im.height != 32:
            raise ValueError("Expected grayscale 32-high PNG")
        if im.width == 1 and im.getextrema() == (255, 255):
            return ()
        if im.width % 32:
            raise ValueError("Incomplete tile")
        tiles = (255 - np.asarray(im)).reshape(32, -1, 32).transpose(1, 0, 2)
        return tuple(sha256(tile.tobytes()).hexdigest() for tile in tiles)


def output_png(keys, ink):
    if keys:
        arr = np.frombuffer(b"".join(ink[k] for k in keys), np.uint8).reshape(
            -1, 32, 32
        )
        image = Image.fromarray(255 - arr.transpose(1, 0, 2).reshape(32, -1))
    else:
        image = Image.new("L", (1, 32), 255)
    f = BytesIO()
    image.save(f, format="PNG")
    return f.getvalue()


def features(head, example):
    counts = Counter()
    for tag, seq in (("g", head), ("g", example), ("h", head)):
        counts.update(tag + k for k in seq)
        counts.update(tag + first + second for first, second in zip(seq, seq[1:]))
    if head:
        for i in range(len(example) - len(head) + 1):
            if example[i : i + len(head)] == head:
                for rel, j in (
                    (-2, i - 2),
                    (-1, i - 1),
                    (1, i + len(head)),
                    (2, i + len(head) + 1),
                ):
                    if 0 <= j < len(example):
                        counts[f"c{rel}{example[j]}"] += 1
    return counts


def incidence(rows, cols, values, shape):
    return sparse.csr_matrix(
        (np.asarray(values, dtype=np.float64), (rows, cols)), shape=shape
    )


def peak_scale(x):
    maximum = x.max(initial=0)
    return x / maximum if maximum > 0 else x


class Planner:
    @classmethod
    def load(cls, path):
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Unexpected checkpoint type")
        return model

    @classmethod
    def fit(cls, rows, spans, weights, pairs, bank):
        """Each paired direction is (positive row, negative row, native witness, degree)."""
        obj = cls()
        obj.vectorizer = DictVectorizer()
        counts = obj.vectorizer.fit_transform(
            features(r["head"], r["example"]) for r in rows
        )
        obj.tfidf = TfidfTransformer(sublinear_tf=True)
        x = obj.tfidf.fit_transform(counts)
        obj.source = x.T.tocsr()
        obj.glosses = {}
        anchors = {}
        frames = {}
        gold = []
        anchor_ids = []
        frame_ids = []
        labelled = []
        for i, (r, span) in enumerate(zip(rows, spans, strict=True)):
            gloss = r["gloss"]
            gold.append(obj.glosses.setdefault(gloss, len(obj.glosses)))
            if span is None:
                continue
            start, end = span
            if not 0 <= start < end <= len(gloss):
                raise ValueError("Invalid training anchor")
            word = gloss[start:end]
            frame = gloss[:start], gloss[end:]
            anchor_ids.append(anchors.setdefault(word, len(anchors)))
            frame_ids.append(frames.setdefault(frame, len(frames)))
            labelled.append(i)
        if not labelled:
            raise ValueError("Empty anchor inventory")
        for _, _, word, _ in pairs:
            anchors.setdefault(word, len(anchors))
        obj.anchors = list(anchors)
        obj.frames = list(frames)
        obj.gloss_list = list(obj.glosses)
        obj.gold = np.array(gold, dtype=np.int32)
        obj.gloss_counts = np.bincount(obj.gold)
        obj.anchor_id = np.full(len(rows), -1, dtype=np.int32)
        obj.frame_id = np.full(len(rows), -1, dtype=np.int32)
        obj.anchor_id[labelled] = anchor_ids
        obj.frame_id[labelled] = frame_ids
        obj.weights = np.asarray(weights)
        shape = len(anchors), len(rows)
        positive = incidence(anchor_ids, labelled, obj.weights[labelled], shape)
        obj.prototype = normalize(positive @ x).T.tocsr()
        a, d, w = [], [], []
        for pos, neg, word, degree in pairs:
            aid = anchors[word]
            a.extend((aid, aid))
            d.extend((pos, neg))
            w.extend((1 / degree, -1 / degree))
        contrast = incidence(a, d, w, shape) @ x
        obj.contrast = normalize(contrast).T.tocsr()
        obj.word_prior = peak_scale(
            np.log1p(np.bincount(anchor_ids, minlength=len(anchors)))
        )
        obj.frame_prior = peak_scale(np.bincount(frame_ids).astype(float))
        obj.word_frames = incidence(
            anchor_ids, frame_ids, np.ones(len(labelled)), (len(anchors), len(frames))
        )
        obj.ink = {k: bank[k] for gloss in obj.glosses for k in gloss}
        return obj

    def predict(self, head, example):
        q = self.tfidf.transform(self.vectorizer.transform([features(head, example)]))
        hits = (q @ self.source).tocsr()
        positives = hits.data > 0
        distances, indices = hits.data[positives], hits.indices[positives]
        order = np.lexsort((indices, -distances))[:64]
        ids = indices[order]
        mass = distances[order] ** 4
        gold_votes = np.bincount(
            self.gold[ids], weights=mass, minlength=len(self.glosses)
        )
        nearest = int(np.argmax(gold_votes if gold_votes.any() else self.gloss_counts))
        valid = self.anchor_id[ids] >= 0
        labelled = ids[valid]
        weight = mass[valid] * self.weights[labelled]
        votes = np.bincount(
            self.anchor_id[labelled], weights=weight, minlength=len(self.anchors)
        )
        scores = (
            0.50 * (q @ self.prototype).toarray()[0]
            + 0.30 * peak_scale(votes)
            + 0.20 * (q @ self.contrast).toarray()[0]
            + 0.01 * self.word_prior
        )
        aid = int(np.argmax(scores))
        word = self.anchors[aid]
        votes = np.bincount(
            self.frame_id[labelled], weights=weight, minlength=len(self.frames)
        )
        frame_scores = (
            0.60 * peak_scale(votes)
            + 0.35 * peak_scale(self.word_frames.getrow(aid).toarray()[0])
            + 0.05 * self.frame_prior
        )
        fid = int(np.argmax(frame_scores))
        before, after = self.frames[fid]
        seq = before + word + after
        return (
            seq,
            self.gloss_list[nearest],
            dict(
                anchor=word,
                frame_id=fid,
                prefix_tiles=len(before),
                suffix_tiles=len(after),
                anchor_score=float(scores[aid]),
                frame_score=float(frame_scores[fid]),
            ),
        )

    def native(self, head_png, example_png):
        return self.predict(read_png(head_png), read_png(example_png))
