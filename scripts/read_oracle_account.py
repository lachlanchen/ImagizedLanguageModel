"""Read all the pictured signs in a presegmented 64-pixel oracle-bone strip."""
import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path

import torch
from ilm.oracle_account_reader import Reader, VIEWS, METHODS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--view", choices=VIEWS, required=True)
    p.add_argument("--method", choices=METHODS, default="context")
    p.add_argument("--model", default="models/oracle_account_reader")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    reader = Reader.load(args.model)
    source = args.source.read_bytes()
    scores = reader.analyze(source, args.view)[args.method]
    result = reader.summarize(scores)
    result["readings"] = [reader.readings[i] for i in scores.argmax(1)]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.html:
        table = []
        for i, (label, prob, readings) in enumerate(zip(result["ids"], result["confidence"], result["readings"])):
            chars = " · ".join(f"{escape(c)} ({n})" for c, n in readings)
            table.append(f"<tr><td>{i+1}</td><td>{escape(label)}</td><td>{chars}</td><td>{prob:.3f}</td></tr>")
        args.html.write_text('<!doctype html><meta charset=utf-8><title>Oracle inscription reading</title>'
                             '<h1>Oracle inscription reading</h1><img alt="Original ordered sign strip" src="data:image/png;base64,'
                             + b64encode(source).decode() + '"><table><tr><th>Position</th><th>Sign ID</th>'
                             '<th>Training readings (counts)</th><th>Probability</th></tr>' + "".join(table) + "</table>")


if __name__ == "__main__":
    main()
