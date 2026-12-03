"""Prepare a Kangxi entry as native ink for the historical passage writer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from ilm.visual_lm.duan_page import pack_note, pack_reply, tile_key
from scripts.etym import duan_historical_evidence as historical
from scripts.etym import duan_passage_lines as lines
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_glyph import png
from scripts.write_historical_passage import pack


def prepare(headword, directory):
    if len(headword) != 1:
        raise ValueError("Supply one dictionary headword")
    edition = historical.Evidence([headword])
    units, _, records, omitted = lines.lookup(edition, headword)
    codes, tiles, _, _ = data.make_palette([dict(pairs=[(headword, "")])])
    if headword not in codes:
        raise ValueError("The source typeface cannot render this headword")
    ink = tiles[codes[headword]]
    key = tile_key(ink)
    head_png = png(pack_reply((key,), {key: ink}))
    page_png = png(pack(units, edition.palette))
    for record in records:
        record["png"] = sha256(
            png(pack_note(record["keys"], edition.palette))
        ).hexdigest()
    manifest = dict(
        edition="Kangxi zidian (1716), Open Kangxi typeset transcription",
        id="kangxi/" + headword,
        headword=headword,
        page=sha256(page_png).hexdigest(),
        units=records,
        omissions=omitted,
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        output = Path(tmp) / "entry"
        output.mkdir()
        (output / "head.png").write_bytes(head_png)
        (output / "page.png").write_bytes(page_png)
        (output / "witness.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        output.rename(directory)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headword", required=True)
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="New directory for native PNGs and the source manifest",
    )
    a = parser.parse_args()
    try:
        page = prepare(a.headword, a.directory)
        print(len(page["units"]), "pictured source units")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
