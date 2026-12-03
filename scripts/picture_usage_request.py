"""Render a typed headword and example into the two PNG inputs of the usage writer."""

import argparse
from pathlib import Path

from scripts.etym import prepare_kaikki_chinese_senses as corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headword", required=True)
    parser.add_argument("--example", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    head, example = map(corpus.clean, (args.headword, args.example))
    if not head or not example:
        parser.error("Both fields must contain visible text")
    keys, palette, missing = corpus.charset_bank(head + example)
    if missing:
        parser.error(
            "The selected font cannot render "
            + ", ".join(x["codepoint"] for x in missing)
        )
    images = [
        corpus.strip(corpus.encode(text, keys), palette) for text in (head, example)
    ]
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, image in zip(("head.png", "example.png"), images):
        image.save(args.directory / name)


if __name__ == "__main__":
    main()
