"""Source-only Open Kangxi lookup. Fetch bound XML with this module's --fetch CLI."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import regex
import requests

from ilm.visual_lm import duan_page
from scripts.etym import prepare_duan_commentary as data

PUBLIC = data.ROOT / "references/evidence/duan_kangxi"
MANIFEST = PUBLIC / "source_manifest.json"
CACHE = data.ROOT / "artifacts/duan_kangxi/xml"
REG = data.ROOT / "references/duan_kangxi_evidence_protocol.md"
HEAD = re.compile(r"<wh\b[^>]*>(.*?)</wh>")
# Source units retain the final punctuation, including incomplete final lines.
PIECE = re.compile(r"[^。！？；.!?;]+[。！？；.!?;]*")
HAN = regex.compile(r"\p{Script=Han}+")
PHONO = regex.compile(r"\p{Script=Han}{2}切|[一二三四五六七八九十廿卅〇零兩百]+部")
COMMENTARY = re.compile(r"段玉裁|段注|段註|說文解字注")
TAG = re.compile(r'<(?:[^>"\']|"[^"]*"|\'[^\']*\')*>|&?kxr-[A-Za-z0-9-]+;?|&[\w#-]+;')
MISSING = "\ufffc"


def fetch():
    m = json.loads(MANIFEST.read_bytes())
    CACHE.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for name, pin in m["files"].items():
            dest = CACHE / name
            if dest.exists():
                if data.hashfile(dest) != pin["sha256"]:
                    raise ValueError(f"Changed cached XML {name}")
                continue
            url = f"https://raw.githubusercontent.com/ksanaforge/kangxizidian/{m['revision']}/xml/{name}"
            reply = session.get(url, timeout=45)
            reply.raise_for_status()
            with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                tmp.write(reply.content)
            path = Path(tmp.name)
            if data.hashfile(path) != pin["sha256"]:
                path.unlink()
                raise ValueError(f"Changed download {name}")
            path.replace(dest)


def visible(line):
    """Map each visible cell back to its exact raw XML line character range."""
    text, locations = [], []
    pos = 0
    for match in TAG.finditer(line):
        for j in range(pos, match.start()):
            if not line[j].isspace():
                text.append(line[j])
                locations.append((j, j + 1))
        if not match[0].startswith("<"):
            # Upstream gaiji entity has no encoded character: never paint a tofu
            # or concatenate the adjacent portions as if it did not exist.
            text.append(MISSING)
            locations.append(match.span())
        pos = match.end()
    for j in range(pos, len(line)):
        if not line[j].isspace():
            text.append(line[j])
            locations.append((j, j + 1))
    return "".join(text), locations


@dataclass(frozen=True)
class Unit:
    file: str
    line: int
    start: int
    end: int
    text: str
    context: str
    complete_line: bool
    length_split: bool
    explanatory: bool
    keys: tuple | None

    @property
    def id(self):
        return f"{self.file}:{self.line}:{self.start}-{self.end}"


def explanatory(text):
    return not PHONO.search(text) and not text.startswith(
        ("古音", "讀若", "讀如", "音")
    )


@lru_cache(maxsize=1)
def _index():
    manifest = json.loads(MANIFEST.read_bytes())
    index = defaultdict(list)
    counts = Counter()
    for name, pin in manifest["files"].items():
        path = CACHE / name
        if data.hashfile(path) != pin["sha256"]:
            raise ValueError(f"Changed source {path}")
        # Preserve original columns even when a headword occurs after a mark.
        s = path.read_bytes().decode("utf-8")
        heads = list(HEAD.finditer(s))
        starts = [0] + [m.end() for m in re.finditer("\n", s)]
        for i, head in enumerate(heads):
            h = head[1]
            if len(h) != 1 or not HAN.fullmatch(h):
                counts["omitted_unaddressable_headers"] += 1
                continue
            end = heads[i + 1].start() if i + 1 < len(heads) else len(s)
            entry = s[head.end() : end]
            if COMMENTARY.search(entry):
                counts["omitted_explicit_duan_entries"] += 1
                continue
            counts["headword_entries"] += 1
            for body in re.finditer(r"<t>(.*?)</t>", entry, re.S):
                position = head.end() + body.start(1)
                for raw in body[1].splitlines(keepends=True):
                    line_no = bisect_right(starts, position)
                    col = position - starts[line_no - 1]
                    position += len(raw)
                    if re.search(r"<(?:zy|ps|sc)\b", raw):
                        counts["omitted_metadata_lines"] += 1
                        continue
                    text, loc = visible(raw)
                    if text:
                        index[h].append((name, line_no, col, text, loc))
    return index, counts


class Evidence:
    """Ordered source-only lookup, optionally restricted to supplied headwords.

    A unit id gives file, one-based line and zero-based half-open raw Unicode
    columns. keys=None denotes unrenderable ink. render(unit) returns a PIL
    grayscale image or None. lookup(missing) returns (). palette holds native
    positive ink bytes. complete_line describes layout, not semantic sufficiency.
    """

    def __init__(self, headwords=None):
        if data.hashfile(data.FONT) != data.FONT_HASH:
            raise ValueError("Changed canonical font")
        index, counts = _index()
        self.counts = dict(counts)
        self.lines = (
            index
            if headwords is None
            else {h: index.get(h, ()) for h in set(headwords)}
        )
        chars = {
            c
            for lines in self.lines.values()
            for _, _, _, text, _ in lines
            for c in text
        }
        chars.discard(MISSING)
        codes, bank, _, _ = data.make_palette(
            [{"pairs": [("".join(sorted(chars)), "")]}]
        )
        self.keys = {ch: duan_page.tile_key(bank[i]) for ch, i in codes.items()}
        self.palette = {duan_page.tile_key(b): b for b in bank}

    @lru_cache(maxsize=8192)
    def lookup(self, headword):
        units = []
        for file, line, col, text, loc in self.lines.get(headword, ()):
            for match in PIECE.finditer(text):
                for start in range(match.start(), match.end(), 96):
                    end = min(start + 96, match.end())
                    piece = text[start:end]
                    keys = tuple(self.keys.get(ch) for ch in piece)
                    units.append(
                        Unit(
                            file,
                            line,
                            col + loc[start][0],
                            col + loc[end - 1][1],
                            piece,
                            text,
                            start == 0 and end == len(text),
                            len(match[0]) > 96,
                            explanatory(match[0]),
                            None if None in keys else keys,
                        )
                    )
        return tuple(units)

    def render(self, unit):
        if unit.keys is None:
            return None
        return duan_page.pack_reply(unit.keys, self.palette)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--headword")
    a = p.parse_args()
    if a.fetch:
        fetch()
    if a.headword:
        evidence = Evidence([a.headword])
        for u in evidence.lookup(a.headword):
            print(u.id, "pictured" if u.keys else "unavailable", u.text)
