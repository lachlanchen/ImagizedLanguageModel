"""Replay the preregistered first 32 Egyptian/German FIT rows against both tables."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import runpy

from scripts.audit_tla_phrase_capacity import certificates
from scripts.etym import tla_translation_data as data


def groups(report):
    for mode in ("context", "ink"):
        for group in report[mode]["phrases"]["groups"]:
            yield mode, group
    for group in report["common_phrases"]["groups"]:
        yield "common", group


def check_witnesses(writer, reports, rows, palette):
    from ilm.tla_phrase_writer import source_words

    needed = {
        edge["witness"]["id"]
        for report in reports
        for _, group in groups(report)
        for edge in group["witness"]
    }
    training = {row.id: row for row in data.train() if row.id in needed}
    keys = {}

    def context_keys(line):
        if line.id not in keys:
            png = data.pack(line.source, palette)
            keys[line.id] = tuple(w["key"] for w in source_words(png, writer.reader))
        return keys[line.id]

    checked = 0
    for report, row in zip(reports, rows, strict=True):
        query_words = tuple(filter(bool, row.source))
        for mode, group in groups(report):
            replay = []
            cursor = 0
            for edge in group["witness"]:
                w = edge["witness"]
                donor = training[w["id"]]
                i, j = w["source"]
                target_start, target_end = w["target"]
                start, end = edge["start"], edge["end"]
                donor_words = tuple(filter(bool, donor.source))
                assert w["component"] == donor.component
                assert start == cursor and 0 <= i < j <= len(donor_words)
                assert j - i == end - start and 0 <= target_start <= target_end <= len(
                    donor.target
                )
                segment = writer.expand(edge["target_ids"])
                assert tuple(donor.target[target_start:target_end]) == segment
                ink_match = donor_words[i:j] == query_words[start:end]
                if mode == "ink":
                    assert ink_match
                else:
                    assert context_keys(donor)[i:j] == context_keys(row)[start:end]
                edge["witness_same_source_ink"] = ink_match
                replay.extend(donor.target[target_start:target_end])
                cursor = end
            assert cursor == len(query_words)
            assert data.H(data.pack(replay, palette)) == report["target_png_sha256"]
            checked += 1
    return checked


def replay(directory):
    from ilm.tla_phrase_writer import PhraseWriter

    writer = PhraseWriter.load(directory)
    palette = data.train_palette()
    rows = list(islice(data.train(), 32))
    assert len(rows) == len({r.id for r in rows}) == 32
    reports = []
    # This standalone stdlib module also works without its package's Torch initializer.
    admits = runpy.run_path(str(data.ROOT / "ilm/visual_lm/phrase_lattice.py"))[
        "admits"
    ]
    old_dp_checks = 0
    totals = {mode: Counter() for mode in ("context", "ink")}
    for r in rows:
        source, target = (data.pack(words, palette) for words in (r.source, r.target))
        result = certificates(writer, source, target)
        assert result["target_verbatim_fit"]
        result.update(
            id=r.id,
            component=r.component,
            source_png_sha256=data.H(source),
            target_png_sha256=data.H(target),
        )
        graphs = []
        for mode, counts in totals.items():
            arm = result[mode]
            graph = [
                {(e["end"], writer.expand(e["target_ids"]), 0) for e in layer}
                for layer in writer.lattice(source, mode)["edges"]
            ]
            assert admits(graph, r.target) == bool(arm["phrases"]["matching_paths"])
            old_dp_checks += 1
            graphs.append(graph)
            beam = writer.predict(source, mode=mode)
            beam_exact = data.read(beam["png"]) == data.read(target)
            arm.update(
                beam_exact=beam_exact,
                beam_png_sha256=data.H(beam["png"]),
                beam_status=beam["status"],
            )
            assert not beam_exact or arm["exact"]
            if arm["route"] == "nearest_fallback":
                assert (
                    beam["status"] == "fallback_nearest" and arm["exact"] == beam_exact
                )
            counts["native_reachable"] += arm["exact"]
            counts["beam_exact"] += beam_exact
            counts["reachable_beam_miss"] += arm["exact"] and not beam_exact
            counts["nearest_fallback"] += arm["route"] == "nearest_fallback"
            counts["single_full_span"] += any(
                g["steps_capped_at_two"] == 1 for g in arm["phrases"]["groups"]
            )
            counts["multiple_emitting_steps"] += any(
                g["emitting_steps_capped_at_two"] == 2 for g in arm["phrases"]["groups"]
            )
        common = [left & right for left, right in zip(*graphs, strict=True)]
        assert admits(common, r.target) == bool(
            result["common_phrases"]["matching_paths"]
        )
        old_dp_checks += 1
        reports.append(result)
    checked = check_witnesses(writer, reports, rows, palette)
    return dict(
        fit_sha256=data.file_hash(directory / "fit.json"),
        preparation_sha256=data.file_hash(data.RECEIPT),
        protocol_sha256=data.file_hash(
            data.ROOT / "references/tla_phrase_capacity_protocol.md"
        ),
        selection="first 32 rows in authenticated FIT file order",
        checked_native_witnesses=checked,
        independent_word_lattice_checks=old_dp_checks,
        totals=totals,
        equal_nearest=sum(r["target_equals_nearest"] for r in reports),
        shared_cover=sum(bool(r["common_phrases"]["matching_paths"]) for r in reports),
        rows=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=data.ROOT / "models/tla_phrase_writer"
    )
    args = parser.parse_args()
    print(json.dumps(replay(args.model), indent=2, allow_nan=False))
