"""Post-freeze physical reference adapter using the original painter recipe."""

from collections import defaultdict
from io import BytesIO
import json

from PIL import Image

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_usage_data as data
from scripts.etym.prepare_shuowen_usage_data import encode, glyphs


def attach_ink(rows, receipt):
    chars = {c for row in rows for c in row["gloss"]}
    records, bank = glyphs(chars)
    fit = Ink.load(
        expected_sha256=receipt["bindings"]["models/seal_gloss_ink/manifest.json"]
    )
    src = data.PUBLIC / "glyphs.json"
    codh.checked_file(src, receipt["files"][src.name])
    source_keys = {c: info["key"] for c, info in json.loads(src.read_bytes()).items()}
    readings = defaultdict(set)
    for c, k in list(source_keys.items()) + list(fit.keys.items()):
        readings[k].add(c)
    for c in chars:
        key = records.get(c, {}).get("key")
        if c in fit.keys:
            codh.check(
                key == fit.keys[c] and bank[key] == fit.palette[key],
                "FIT character ink changed",
            )
        if c in source_keys:
            codh.check(key == source_keys[c], "Source and target ink disagree")
        if key is not None:
            readings[key].add(c)
    for r in rows:
        text = r["gloss"]
        codh.check(text.endswith("也"), "Unexpected target terminator")
        keys = [records.get(c, {}).get("key") for c in text]
        missing = sorted({c for c, k in zip(text, keys) if k is None})
        aliases = {
            c: sorted(readings[k])
            for c, k in zip(text, keys)
            if k and len(readings[k]) > 1
        }
        png = None
        if not missing:
            png, _ = encode(keys, bank)
            if all(c in fit.keys for c in text):
                codh.check(png == fit.render(text), "Complete FIT rendering differs")
            with Image.open(BytesIO(png)) as image:
                codh.check(
                    image.mode == "L" and image.size == (len(keys) * 32, 32),
                    "Malformed target PNG",
                )
                for j, k in enumerate(keys):
                    cell = (
                        image.crop((j * 32, 0, (j + 1) * 32, 32))
                        .tobytes()
                        .translate(data.INVERT)
                    )
                    codh.check(
                        bank[k] == cell and codh.digest(cell) == k,
                        "Unbound target tile",
                    )
        r.update(
            target_keys=keys,
            body_keys=keys[:-1],
            target_png=codh.digest(png) if png is not None else None,
            target_png_bytes=png,
            target_missing=missing,
            target_aliases=aliases,
            outside_fit_painter=sorted(set(text) - fit.keys.keys()),
        )
