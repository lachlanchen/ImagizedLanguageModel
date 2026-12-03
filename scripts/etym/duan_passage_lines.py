"""Assemble intact Open Kangxi source lines and retain their edition coordinates."""

from functools import lru_cache
from itertools import groupby
import re
from ilm.visual_lm.duan_historical_passage import LIMIT, Unit
from scripts.etym import duan_historical_evidence as hist


@lru_cache(maxsize=36)
def volume(name):
    return (hist.CACHE / name).read_text().splitlines()


def assemble(pieces, get_line):
    units, runs, records = [], [], []
    omitted = []
    for (name, line), parts in groupby(pieces, key=lambda u: (u.file, u.line)):
        parts = tuple(parts)
        text = "".join(u.text for u in parts)
        start, end = parts[0].start, parts[-1].end
        raw = get_line(name, line)
        reasons = []
        if (
            any(u.context != text for u in parts)
            or hist.visible(raw[start:end])[0] != text
        ):
            reasons.append("incomplete_line")
        if any(u.keys is None for u in parts):
            reasons.append("unrenderable")
        if len(text) > LIMIT:
            reasons.append("overlong")
        if not reasons and len(units) == 32:
            reasons.append("unit_limit")
        if reasons:
            omitted.append(
                dict(file=name, line=line, start=start, end=end, reasons=reasons)
            )
            continue
        keys = tuple(k for u in parts for k in u.keys)
        if len(keys) != len(text):
            raise ValueError("A visible source character has no tile")
        off = 0
        han = []
        for u in parts:
            if u.explanatory:
                han.extend(
                    (off + m.start(), u.keys[m.start() : m.end()])
                    for m in hist.HAN.finditer(u.text)
                )
            off += len(u.keys)
        if records:
            previous = records[-1]
            # A successor explicitly marked as a new definition, reading, or
            # citation gets its own scope. Uninterrupted wrapped lines in the
            # same main-text block can be copied together.
            adjacent = previous["file"] == name and previous["line"] + 1 == line
            prevraw = get_line(name, line - 1) if adjacent else ""
            join = adjacent and not re.search(
                r"</?(?:t|wh|d|ph|zy|ps|sc|pb)\b",
                prevraw[previous["end"] :] + raw[:start],
            )
            join = (
                join
                and not any(c in text for c in "曰云謂言引注註傳按案《》「」『』")
                and not text.startswith("又")
            )
            previous["join_next"] = join
            units[-1] = Unit(units[-1].keys, join)
            if join and len(units[-1].keys) + len(keys) > LIMIT:
                omitted.append(
                    dict(
                        file=name,
                        line=line - 1,
                        through_line=line,
                        reasons=["overlong_pair"],
                    )
                )
        records.append(
            dict(
                file=name,
                line=line,
                start=start,
                end=end,
                text=text,
                keys=keys,
                source_ids=[u.id for u in parts],
                join_next=False,
            )
        )
        units.append(Unit(keys))
        runs.append(tuple(han))
    return tuple(units), tuple(runs), records, omitted


def lookup(evidence, head):
    return assemble(evidence.lookup(head), lambda name, line: volume(name)[line - 1])
