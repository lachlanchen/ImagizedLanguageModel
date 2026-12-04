from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.freeze_visual_sentence_translation import generate
from scripts.translate_visual_text import transcribe
from scripts.write_visual_usage import native, png


def test_source_only_release_replays_each_arm_and_domain_exchange():
    rasters = [png(Image.new("L", (32, 32), i)) for i in range(4)]
    keys = [native(raw)[0][0] for raw in rasters]

    class Reader:
        labels = (None, *keys)

        def condition(self, raw):
            vector = np.zeros(1024, dtype=np.float32)
            vector[rasters.index(raw)] = 1
            return SimpleNamespace(vector=vector)

        def free(self, state):
            return rasters[int(state.vector.argmax())], "eos", 1

        def next_logits(self, state, prefix):
            return np.zeros(len(self.labels))

        def render(self, sequence):
            assert len(sequence) == 1
            return rasters[keys.index(sequence[0])]

    def nearest(vector):
        return [int(vector.argmax())], [1.0], [1.0]

    bank = SimpleNamespace(
        targets=[(k,) for k in keys],
        target_ids=list("0123"),
        neighbours=nearest,
        lexical=lambda x: (str(keys.index(x[0])), keys.index(x[0]), 1.0),
    )
    sources = [
        SimpleNamespace(id=str(i), domain="AB"[i % 2], component=str(i), png=raw)
        for i, raw in enumerate(rasters)
    ]
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        cases, vectors = generate(
            sources, dict(genuine=Reader(), permuted=Reader()), bank, archive
        )
    with ZipFile(stream) as archive:
        assert len(archive.namelist()) == len(rasters)
        for i, row in enumerate(cases):
            assert row["arms"]["exchanged"]["donor_id"] == str((i + 2) % 4)
            assert len(row["arms"]) == 6
            for name, answer in row["arms"].items():
                raw = archive.read(answer["png"] + ".png")
                assert raw == rasters[(i + 2) % 4 if name == "exchanged" else i]
                assert sha256(raw).hexdigest() == answer["png"]
                assert answer["length"] == 1
    assert set(vectors) == {"genuine", "permuted"}
    for matrix in vectors.values():
        assert list(matrix.argmax(axis=1)) == list(range(4))


def test_transcription_exposes_ambiguous_or_unknown_cells():
    raw = png(Image.new("L", (32, 32), 27))
    k = native(raw)[0][0]
    reading = transcribe(raw, 1, {k: ["a", "а"]})
    assert reading["text"] == "a" and reading["uncertain"][0]["position"] == 0
    assert transcribe(raw, 1, {}) == {
        "text": "�",
        "uncertain": [{"position": 0, "candidates": []}],
    }
