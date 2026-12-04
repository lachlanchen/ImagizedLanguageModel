"""Read a native Egyptian line and inspect its pictured dictionary evidence."""

import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from ilm.tla_dictionary_reader import DictionaryReader

ROOT = Path(__file__).resolve().parents[1]


def picture(png, label):
    return f'<img src="data:image/png;base64,{b64encode(png).decode()}" alt="{escape(label, quote=True)}">'


def page(reader, png, response):
    rows = []
    with Image.open(BytesIO(png)) as im:
        for w in response["words"]:
            crop = BytesIO()
            im.crop((32 * w["start"], 0, 32 * w["end"], 32)).save(crop, format="PNG")
            witnesses = []
            for idx in w["witness_indices"]:
                records = reader.entries[idx]
                labels = []
                for entry in records:
                    label = entry["lemma_id"]
                    fields = [
                        entry["edition"],
                        str(entry["row"]),
                        label,
                        entry["name"] or "",
                        *entry["german"],
                    ]
                    labels.append(" · ".join(escape(str(v)) for v in fields if v))
                witnesses.append(
                    picture(reader.dictionary_png(idx), "Dictionary spelling")
                    + "<br>"
                    + "<br>".join(labels)
                )
            if w["known"]:
                reason = "Attested training spelling"
            elif not witnesses:
                reason = "Training spelling is at least as close"
            elif len(w["tied_lemmas"]) > 1:
                reason = "Closest dictionary entries disagree"
            else:
                reason = f'Dictionary distance {w["dictionary_distance"]}, training distance {w["train_distance"]}'
            rows.append(
                f'<tr id="word-{w["word"]}"><td>{w["position"]+1}</td><td>{picture(crop.getvalue(),"Pictured word")}</td><td>{escape(w["baseline"])}</td><td>{escape(w["full"])}<small>{reason}</small></td><td>{"<hr>".join(witnesses) or "—"}</td></tr>'
            )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Egyptian dictionary readings</title><style>body{font:16px/1.5 system-ui;color:#223633;margin:2rem auto;padding:0 1rem;max-width:75rem}figure,main{overflow:auto;margin:1rem 0}table{border-collapse:collapse;width:100%}td,th{padding:.6rem;text-align:left;border-bottom:1px solid #cfdbd2;vertical-align:top}small{display:block}tr:target{background:#fcf3cb}footer{font-size:.9rem}</style><h1>Egyptian dictionary readings</h1><figure>"""
        + picture(png, "Complete pictured Egyptian source")
        + """</figure><main><table><thead><tr><th>Word</th><th>Source</th><th>Training lemma</th><th>Suggested lemma</th><th>Closest qualifying dictionary records</th></tr></thead><tbody>"""
        + "".join(rows)
        + """</tbody></table></main><footer>The images show typeset sign sequences. Dictionary labels give edition, source row, lemma ID, citation form and any recorded German wording. TLA 2018 and 2025, Berlin-Brandenburg and Saxon Academies, CC BY-SA 4.0. Stored wording can include multiple senses.</footer></html>"""
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--model", type=Path, default=ROOT / "models/tla_dictionary_reader")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    files = [x.resolve() for x in (args.source, args.output, args.html) if x]
    if len(set(files)) != len(files):
        p.error("Supply distinct source and output files")
    reader = DictionaryReader.load(args.model)
    raw = args.source.read_bytes()
    result = reader.predict(raw)
    if args.html:
        args.html.write_text(page(reader, raw, result), encoding="utf-8")
    for w in result["words"]:
        w["dictionary_entries"] = [reader.entries[i] for i in w["witness_indices"]]
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
