"""Address the first WordNet sense of one base without loading a visual model."""

from functools import lru_cache
import re
from zipfile import ZipFile

from scripts.etym.prepare_affix_definitions import (
    WN,
    PINS,
    definition,
    file_sha,
    usable,
)

PARTS = ("noun", "verb", "adj", "adv")


@lru_cache(maxsize=1)
def _archive():
    if file_sha(WN) != PINS[WN]:
        raise ValueError("WordNet archive differs from the registered source")
    return WN


@lru_cache(maxsize=len(PARTS))
def _index(pos):
    with ZipFile(_archive()) as archive:
        # The sentinel includes a possible first entry. Match entire index keys.
        return b"\n" + archive.read("wordnet/index." + pos)


@lru_cache(maxsize=4096)
def _lookup(word):
    prefix = b"\n" + word.encode("ascii") + b" "
    for pos in PARTS:
        index = _index(pos)
        at = index.find(prefix)
        if at < 0:
            continue
        line_end = index.find(b"\n", at + 1)
        fields = index[at + 1 : line_end if line_end >= 0 else len(index)].split()
        offset = fields[-int(fields[2])]
        with ZipFile(_archive()) as archive, archive.open(
            "wordnet/data." + pos
        ) as stream:
            stream.seek(int(offset))
            record = stream.readline()
        if record.split(b" ", 1)[0] != offset:
            raise ValueError("WordNet synset offset mismatch")
        text = definition(record.split(b" | ", 1)[1].decode("utf8"))
        return (text, pos, offset.decode("ascii")) if usable(text) else None
    return None


def read_base_sense(word):
    """Read the addressed rank-one base record, in noun/verb/adj/adv priority."""
    if not re.fullmatch("[a-z]+", word or ""):
        return None
    record = _lookup(word)
    if record is None:
        return None
    text, pos, offset = record
    return text, dict(pos=pos, rank=1, offset=offset)
