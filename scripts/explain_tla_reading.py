"""Write a standalone interlinear reading of a pictured Egyptian line."""

import argparse
import base64
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image
from ilm.tla_contextual_reader import Reader

ROOT = Path(__file__).resolve().parents[1]


def data_uri(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def reading_page(raw, reading):
    if sha256(raw).hexdigest() != reading["source_sha256"]:
        raise ValueError("Reading belongs to another image")
    table = []
    with Image.open(BytesIO(raw)) as line:
        for w in reading["words"]:
            word = line.crop((32 * w["start"], 0, 32 * w["end"], 32))
            png = BytesIO()
            word.save(png, format="PNG")
            pred = w["predicted"]
            lemma = pred["lemma_id"]
            record = w["dictionary"] or {}
            spelling = pred["transliteration"] or "Unknown"
            identity = escape(lemma) if lemma else "Unknown"
            morph = (
                " · ".join(
                    escape(value)
                    for value in (pred["upos"], pred["grammatical_gloss"])
                    if value
                )
                or "Unknown"
            )
            senses = record.get("wording", [])
            if senses:
                gloss = "<br>".join(escape(s) for s in senses)
                edition = record["edition"]
                rows = record.get("entries", {}).get(edition, [])
                citation = ", ".join(str(row["row"]) for row in rows)
                if record.get("status") == "ambiguous":
                    gloss += "<small>Multiple or ambiguous dictionary readings</small>"
                gloss += (
                    "<small>"
                    + escape(str(edition))
                    + " · "
                    + escape(citation)
                    + "</small>"
                )
            else:
                gloss = "No German lexical wording"
            probabilities = w["marginals"]["lemma_id"]
            candidates = (
                ", ".join(f"{escape(s)} ({p:.1%})" for s, p in probabilities[:3])
                or "Unseen word image"
            )
            table.append(
                f'<tr id="word-{w["word"]}"><td><img src="{data_uri(png.getvalue())}" alt="Word {w["position"]+1}, cells {w["start"]} to {w["end"]}"></td>'
                f'<td>{escape(spelling)}<small>Lemma {identity}</small></td><td>{morph}</td><td>{gloss}</td><td>{candidates}</td></tr>'
            )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Egyptian word readings</title>
<style>body{font:16px/1.55 'Source Sans 3',system-ui,sans-serif;color:#24231f;background:#faf9f5;margin:2.5rem auto;padding:0 1.2rem;max-width:70rem}
h1{font:normal 2.5rem Georgia,serif}figure{margin:1rem 0;background:white;padding:1rem;overflow:auto}.results{overflow:auto}
table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;vertical-align:top;padding:.7rem;border-bottom:1px solid #d8d4cb}
tr:target{background:#ffefbf}th{font-size:.88rem}small{display:block;color:#585648}img{display:block}footer{margin-top:1rem;font-size:.9rem}</style>
<h1>Egyptian word readings</h1><figure><img alt="Complete pictured source" src='"""
        + data_uri(raw)
        + """'></figure>
<div class="results"><table><thead><tr><th>Word image</th><th>Transliteration and lemma</th><th>Grammar</th><th>German dictionary wording</th><th>Leading lemma probabilities</th></tr></thead><tbody>"""
        + "".join(table)
        + """</tbody></table></div>
<footer>Each field shows its most probable reading in the pictured context. German wording comes from the dictionary entry for the selected lemma. Edition and row numbers identify the source. Sentence annotations and dictionary material are credited to the Thesaurus Linguae Aegyptiae and the contributing academies under CC BY-SA 4.0.</footer></html>"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--source", type=Path, help="Original 32-pixel-high native Egyptian sign strip"
    )
    group.add_argument(
        "--text", help="Linear Egyptian hieroglyphs, separated into words by spaces"
    )
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/tla_contextual_reader"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.source is None:
        from scripts.etym.tla_translation_data import encode, pack

        palette = {}
        raw = pack(encode(args.text, "source", palette), palette)
    else:
        if args.source.resolve() == args.output.resolve():
            parser.error("Supply different source and output paths")
        raw = args.source.read_bytes()
    reader = Reader.load(args.model)
    args.output.write_text(
        reading_page(raw, reader.predict(raw, mode="context")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
