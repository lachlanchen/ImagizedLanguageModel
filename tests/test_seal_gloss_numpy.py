from hashlib import sha256

import numpy as np
from PIL import Image

from ilm.seal_gloss import canonical
from ilm.seal_gloss_numpy import FIELDS, NumpySealReader


def test_blank_exact_exclusion_and_first_gallery_tie():
    image = Image.new("L", (9, 9), 255)
    image.putpixel((2, 2), 0)
    address = sha256(canonical(image).tobytes()).hexdigest()
    rows = [
        dict(head="甲", ref="exact", canonical_sha256=address),
        dict(head="乙", ref="first", canonical_sha256="other"),
        dict(head="甲", ref="last", canonical_sha256="another"),
    ]
    entries = {h: dict(id=i, gloss=h, text=h) for i, h in enumerate("甲乙")}
    reader = NumpySealReader(
        lambda _: np.zeros(96, np.float32),
        dict(rows=rows, entries=entries),
        np.zeros((3, 324), np.float32),
        np.zeros((3, 96), np.float32),
    )
    assert reader.read(image)["ref"] == "first"
    assert reader.read(Image.new("L", (4, 4), 255)) == dict.fromkeys(FIELDS)
    reader.hashes[:] = address
    assert reader.read(image) == dict.fromkeys(FIELDS)
