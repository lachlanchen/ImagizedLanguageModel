"""Read which occurrence a pictured instruction selects, sharing evidence across names."""
import numpy as np

from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids


class StageReader(ModifierReader):
    history = (0, 1, 2, 6, 7, 8)
    markers = (-1, -2, -3)  # Disjoint from unsigned optical fingerprints.

    def __init__(self, anchors, mode, coef=None, bias=None):
        if mode not in {"canonical-stage", "shared-stage"}:
            raise ValueError(mode)
        super().__init__(anchors, "ordered", coef, bias)
        self.mode = mode
        self.stage_starts = {
            first: [(pattern, k) for pattern, k in hits if k < 3]
            for first, hits in self.starts.items()
        }
        encoded = [[(tag,)] for tag in self.markers] + anchors[3:]
        self.fragments = ModifierReader(encoded, "ordered")

    def segment(self, ids):
        """Longest pictured alias at each position; other glyphs pass through."""
        result = []
        i = 0
        while i < len(ids):
            for pattern, k in self.stage_starts.get(ids[i], ()):
                if ids[i:i + len(pattern)] == pattern:
                    result.append(self.markers[k])
                    i += len(pattern)
                    break
            else:
                result.append(ids[i])
                i += 1
        return tuple(result)

    def views(self, segmented):
        if self.mode == "canonical-stage":
            return [self.fragments.matrix(segmented)]
        matrices = []
        for target in (None, *self.markers):
            transformed = [
                tuple(cell if cell >= 0 else (-1 if cell == target else -2) for cell in seq)
                for seq in segmented
            ]
            matrices.append(self.fragments.matrix(transformed))
        return matrices

    def logits(self, views, coef, bias):
        if self.mode == "canonical-stage":
            return views[0] @ coef.T + bias
        scores = np.empty((views[0].shape[0], 12), dtype=np.float64)
        scores[:, self.history] = views[0] @ coef[:6].T + bias[:6]
        for i, mat in enumerate(views[1:]):
            scores[:, [3 + i, 9 + i]] = mat @ coef[6:].T + bias[6:]
        return scores

    def locate(self, cells):
        views = self.views([self.segment(ink_ids(cells))])
        scores = self.logits(views, self.coef, self.bias)[0]
        return int(np.argmax(scores)), scores.tolist()
