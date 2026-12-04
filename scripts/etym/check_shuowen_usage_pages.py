"""Locate each preregistered heading in the verified local photograph for reading."""

from io import BytesIO
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as data
from scripts.etym.qualify_shuowen_usage import OUT, PRIVATE, page_cache


def main():
    cv2.setNumThreads(1)
    pages = page_cache()
    rows = data.read_jsonl(PRIVATE / "page_sample.jsonl.gz")
    sample = json.loads((OUT / "census.json").read_bytes())["page_sample"]
    locations = []
    with codh.crop_archive() as read_crop:
        for i, (row, case) in enumerate(zip(rows, sample, strict=True)):
            assert (row["id"], row["start"]) == (case["id"], case["quote_start"])
            path, pin = pages[row["page"]]
            assert pin == case["page_sha256"]
            with Image.open(path) as image:
                gray = np.asarray(image.convert("L"))
                head = np.asarray(
                    Image.open(BytesIO(read_crop(row["id"]))).convert("L")
                )
                x, y, w, h = row["xywh"]
                left, top = max(0, round(0.582 * x) - 36), max(0, round(0.582 * y) - 36)
                window = gray[
                    top : round(0.582 * (y + h)) + 36,
                    left : round(0.582 * (x + w)) + 36,
                ]
                candidates = []
                for scale in np.arange(0.562, 0.604, 0.002):
                    patch = cv2.resize(
                        head,
                        (round(w * scale), round(h * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                    corr = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
                    _, val, _, (xx, yy) = cv2.minMaxLoc(corr)
                    candidates.append(
                        (val, left + xx, top + yy, patch.shape[1], patch.shape[0])
                    )
                score, xx, yy, ww, hh = max(candidates)
                # Include adjacent columns and wrap to the next left-hand column if needed.
                box = [
                    max(0, xx - 240),
                    max(0, yy - 20),
                    min(image.width, xx + ww + 65),
                    min(image.height, yy + hh + 1200),
                ]
                detail = image.convert("L").crop(box)
                draw = ImageDraw.Draw(detail)
                draw.rectangle(
                    (
                        xx - box[0] - 2,
                        yy - box[1] - 2,
                        xx + ww - box[0] + 1,
                        yy + hh - box[1] + 1,
                    ),
                    outline=110,
                )
                detail.save(PRIVATE / f"read-{i+1}.png")
                locations.append(
                    dict(
                        id=row["id"],
                        page=row["page"],
                        page_sha256=pin,
                        page_url=row["source_url"],
                        page_size=list(image.size),
                        coordinates=row["xywh"],
                        web_xywh=[xx, yy, ww, hh],
                        correlation=score,
                        inspection_box=box,
                    )
                )
    (OUT / "locations.json").write_text(
        json.dumps(locations, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
