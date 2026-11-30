"""Real handwriting as 32x32 cells: the Traditional Chinese Handwriting Dataset
(AI.FREE Team, from STUST EECS; CC BY-NC-SA 4.0), common-characters release.

Reads the four pinned archives in data/hand/raw (see data/hand/sources.json) and
writes data/hand/{cells.npy, char.npy, sample.npy, stats.json}. Ink is 255 on 0, as
in every other cell of this project. Images stay out of the repository.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, Z = ROOT / "data/hand/raw", ROOT / "data/hand", ROOT / "data/zh_glyph"
BASE = "https://raw.githubusercontent.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset/master/data/cleaned_data(50_50)-20200420T071507Z-%s.zip"
SHA = {
    "001": "85058afed57615af0f0739b0b57137fb3249628e5081fed3f651af3ee1282f28",
    "002": "f96ec438532aef71db051421473377ab563ef645c83c1b0b5183844461fa1c5d",
    "003": "0a3a76136c8f879066d008f8119f329aa6d78f17ef8599d48a0f43ffb69ccab0",
    "004": "1679bcad268525ccbc9b04c89ad577dcad0fa7cfd2dad026e8e86c2f6ddaad48",
}


def cell(png):
    im = Image.open(io.BytesIO(png)).convert("L")
    a = np.asarray(im).astype(np.float32)
    if a.mean() > 127:  # dark ink on a light ground
        a = 255 - a
    a[a < 48] = 0
    ys, xs = np.nonzero(a)
    if len(ys) == 0:
        return np.zeros((32, 32), np.uint8)
    a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = a.shape
    s = 28 / max(h, w)
    im = Image.fromarray(a.astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    out = np.zeros((32, 32), np.uint8)
    b = np.asarray(im)
    oy, ox = (32 - b.shape[0]) // 2, (32 - b.shape[1]) // 2
    out[oy : oy + b.shape[0], ox : ox + b.shape[1]] = b
    return out


def main():
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    oidx = {c: i for i, c in enumerate(omega)}
    cells, char, sample, outside = [], [], [], set()
    for part, sha in SHA.items():
        p = RAW / f"part_{part}.zip"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, part
        z = zipfile.ZipFile(p)
        for info in z.infolist():
            name = info.filename.encode("cp437").decode("utf-8") if not info.flag_bits & 0x800 else info.filename
            stem = Path(name).stem
            if not name.endswith(".png") or "_" not in stem:
                continue
            c, k = stem.rsplit("_", 1)
            if c not in oidx:
                outside.add(c)
                continue
            cells.append(cell(z.read(info)))
            char.append(oidx[c])
            sample.append(int(k))
    cells, char, sample = np.stack(cells), np.array(char, np.int32), np.array(sample, np.int16)
    order = np.lexsort((sample, char))
    cells, char, sample = cells[order], char[order], sample[order]
    np.save(OUT / "cells.npy", cells), np.save(OUT / "char.npy", char), np.save(OUT / "sample.npy", sample)
    test = np.load(Z / "test.npy").astype(np.int64)
    counts = np.load(Z / "counts.npy").astype(np.int64)
    has = np.zeros(len(omega), bool)
    has[np.unique(char)] = True
    per = np.bincount(char, minlength=len(omega))[has]
    stats = dict(
        images=int(len(cells)), characters=int(has.sum()), characters_outside_inventory=len(outside), empty_cells=int((cells.reshape(len(cells), -1).max(1) == 0).sum()),
        samples_per_character=dict(min=int(per.min()), median=float(np.median(per)), max=int(per.max())), sample_index_range=[int(sample.min()), int(sample.max())],
        share_of_test_tokens=float(has[test[1:]].mean()), share_of_training_tokens=float(counts[has].sum() / counts.sum()))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    (OUT / "sources.json").write_text(json.dumps(dict(
        name="Traditional Chinese Handwriting Dataset (common characters, 50x50)", licence="CC BY-NC-SA 4.0",
        attribution="AI.FREE Team, developed from STUST EECS Chinese MNIST; https://github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset",
        files={f"part_{k}.zip": dict(url=BASE % k, sha256=v) for k, v in SHA.items()}), indent=1) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
