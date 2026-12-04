"""Use the native Egyptian retriever or the glossary-assisted local German writer."""

import argparse
from pathlib import Path
import subprocess
import sys

from ilm.visual_lm.tla_analogical_writer import EgyptianWriter, read_words
from ilm.visual_lm.tla_routing import selective_route
from scripts.etym import tla_translation_data as data

MODEL = data.ROOT / "models/tla_analogical_writer"


def decide(writer, source):
    answer = writer.predict(source, mode="retrieval")
    template = writer.template(answer["training_id"])
    route = selective_route(read_words(source), template["source"])
    return answer, dict(
        source=data.H(source),
        training_id=answer["training_id"],
        nearest_png=data.H(answer["png"]),
        **route,
    )


def main():
    from scripts.write_tla_glossary import immutable

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Prepare the local request without calling Qwen",
    )
    args = parser.parse_args()
    source = args.source.read_bytes()
    nearest, route = decide(EgyptianWriter.load(MODEL), source)
    dest = args.out_dir
    immutable(dest / "source.png", source)
    immutable(dest / "route.json", data.dump(route))
    if route["branch"] == "learned":
        immutable(dest / "answer.png", nearest["png"])
        immutable(
            dest / "result.json",
            data.dump(dict(**route, stop=nearest["stop"], png=route["nearest_png"])),
        )
    else:
        command = [
            sys.executable,
            "-m",
            "scripts.write_tla_glossary",
            "--source",
            str(args.source),
            "--reader-mode",
            "context",
            "--out-dir",
            str(dest),
        ]
        if args.plan_only:
            command.append("--plan-only")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
