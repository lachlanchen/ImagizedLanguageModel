"""Read an original seal crop with the released optical dictionary."""
import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ilm.seal_gloss_reader import SealReader


def image_url(raw):
    with Image.open(BytesIO(raw)) as im:
        mime = Image.MIME.get(im.format, "application/octet-stream")
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def write_card(path, source, reader, answer):
    witness = ""
    if answer["ref"] is not None:
        k = next(i for i, row in enumerate(reader.rows) if row["ref"] == answer["ref"])
        mask = np.unpackbits(reader.bits[k]).reshape(48, 48)
        png = BytesIO()
        Image.fromarray((1-mask)*255).save(png, format="PNG")
        witness = f'<figure><img alt="Reference glyph" src="{image_url(png.getvalue())}"><figcaption>Normalized reference glyph</figcaption></figure>'
    wording = escape(answer["text"] or "")
    head = escape(answer["head"] or "No reading")
    opening = escape(answer["gloss"] or "")
    address = escape(answer["ref"] or "")
    path.write_text(f"""<!doctype html><meta charset="utf-8"><title>Seal dictionary reading</title>
<style>body{{font:18px/1.5 system-ui;margin:2rem auto;padding:0 1rem;max-width:720px;color:#18150f}}
section{{display:flex;gap:2rem;align-items:end;flex-wrap:wrap}}figure{{margin:0}}img{{height:145px;max-width:100%;object-fit:contain}}
figcaption,small{{font-size:.83rem;color:#514f49}}h1{{margin-bottom:.2rem}}p[lang]{{font:1.6rem/1.6 serif}}code{{overflow-wrap:anywhere}}</style>
<h1>Seal dictionary reading</h1><section><figure><img alt="Original query" src="{image_url(source)}">
<figcaption>Original query</figcaption></figure>{witness}</section>
<p lang="zh-Hant">{head}　{opening}</p><p lang="zh-Hant">{wording}</p>
<small>Xu Shen · <i>Shuowen Jiezi</i> · entry {answer["xu_id"] or "unavailable"}<br><code>{address}</code></small>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="models/seal_gloss_reader")
    parser.add_argument("--arm", default="open_learned",
                        choices=[f"{s}_{m}" for s in ("open", "closed") for m in ("learned", "optical", "pixel", "shuffled")] + ["frequency", "all"])
    parser.add_argument("--html", type=Path, help="Write a self-contained reading card for the selected arm")
    args = parser.parse_args()
    if args.html and args.arm == "all":
        parser.error("--html requires one selected arm")
    torch.set_num_threads(1)
    reader = SealReader.load(args.model)
    source = args.image.read_bytes()
    result = reader.read(source)
    selected = result if args.arm == "all" else result["arms"][args.arm]
    if args.html:
        write_card(args.html, source, reader, selected)
    print(json.dumps(selected, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
