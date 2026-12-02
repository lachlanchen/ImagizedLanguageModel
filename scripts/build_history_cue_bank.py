"""Pack the original visual training questions and familiar cues without storing their text."""

import numpy as np
from scripts.train_page_inventory import (
    MODEL,
    OUT,
    question_bank,
    pixels,
    write_json,
    sha,
)


def main():
    dest = MODEL / "pictured_cues.npz"
    if dest.exists():
        raise FileExistsError(dest)
    ids = {}
    glyphs = []
    sequence = []
    offsets = [0]
    groups = []
    for g, group in enumerate(question_bank()):
        for q in group:
            groups.append(g)
            for cell in pixels(q):
                key = cell.tobytes()
                if key not in ids:
                    ids[key] = len(glyphs)
                    glyphs.append(cell)
                sequence.append(ids[key])
            offsets.append(len(sequence))
    np.savez_compressed(
        dest,
        glyphs=np.stack(glyphs),
        indices=np.asarray(sequence, np.int32),
        offsets=np.asarray(offsets, np.int32),
        groups=np.asarray(groups, np.int32),
    )
    write_json(
        OUT / "cue_bank.json",
        dict(
            groups=len(set(groups)),
            wordings=len(groups),
            glyphs=len(glyphs),
            bytes=dest.stat().st_size,
            sha256=sha(dest),
        ),
    )


if __name__ == "__main__":
    main()
