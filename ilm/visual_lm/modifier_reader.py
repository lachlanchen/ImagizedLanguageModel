"""Read the local ink on either side of an occurrence of a pictured field name."""

from collections import Counter, defaultdict
from zlib import crc32

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


def ink_ids(cells):
    return tuple(crc32(cell.tobytes()) for cell in cells)


class ModifierReader:
    dimensions = 32768
    radius = 12

    def __init__(self, anchors, mode, coef=None, bias=None):
        if mode not in {"local", "pooled", "ordered"}:
            raise ValueError(mode)
        self.anchors = anchors
        self.mode = mode
        self.coef, self.bias = coef, bias
        self.starts = defaultdict(list)
        for kind, forms in enumerate(anchors):
            for pattern in forms:
                self.starts[pattern[0]].append((tuple(pattern), kind))
        for values in self.starts.values():
            values.sort(key=lambda item: -len(item[0]))

    def features(self, ids):
        counts = Counter()

        def add(span, channel):
            for i in range(len(span)):
                code = 0x811C9DC5 ^ ((channel + 1) * 0x9E3779B1)
                for value in span[i : i + 4]:
                    code = ((code ^ value) * 0x01000193) & 0xFFFFFFFF
                    counts[(code ^ (code >> 16)) % self.dimensions] += 1

        add(ids, 0)
        i = 0
        while self.mode != "local" and i < len(ids):
            for pattern, kind in self.starts.get(ids[i], ()):
                end = i + len(pattern)
                if ids[i:end] == pattern:
                    channel = 1 + 2 * kind
                    add(ids[max(0, i - self.radius) : i], channel)
                    add(
                        ids[end : end + self.radius],
                        channel + int(self.mode == "ordered"),
                    )
                    i = end
                    break
            else:
                i += 1
        return counts

    def matrix(self, strips):
        indices, data, pointers = [], [], [0]
        for strip in strips:
            feats = self.features(strip)
            indices.extend(feats)
            data.extend(feats.values())
            pointers.append(len(indices))
        mat = csr_matrix(
            (np.log1p(np.asarray(data, dtype=np.float64)), indices, pointers),
            shape=(len(pointers) - 1, self.dimensions),
        )
        return normalize(mat, copy=False)

    def locate(self, cells):
        scores = (self.matrix([ink_ids(cells)]) @ self.coef.T)[0] + self.bias
        return int(np.argmax(scores)), scores.tolist()

    def save(self, path):
        forms, offsets, groups = [], [0], []
        for k, anchors in enumerate(self.anchors):
            for span in anchors:
                forms.extend(span)
                offsets.append(len(forms))
                groups.append(k)
        np.savez_compressed(
            path,
            mode=self.mode,
            forms=np.asarray(forms, np.uint32),
            offsets=offsets,
            groups=groups,
            coef=self.coef,
            bias=self.bias,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            anchors = [[] for _ in range(6)]
            for g, a, b in zip(
                d["groups"], d["offsets"][:-1], d["offsets"][1:], strict=True
            ):
                anchors[g].append(tuple(map(int, d["forms"][a:b])))
            mode = str(d["mode"])
            impl = cls
            if mode in {"shared-stage", "canonical-stage"}:
                from ilm.visual_lm.stage_reader import StageReader

                impl = StageReader
            rows = 8 if mode == "shared-stage" else 12
            if d["coef"].shape != (rows, cls.dimensions) or d["bias"].shape != (rows,):
                raise ValueError("Incompatible visual request model")
            return impl(anchors, mode, d["coef"], d["bias"])
