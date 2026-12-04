"""Compare the independent cell ledger with the externally signed producer scores."""

import argparse
import json
from pathlib import Path

from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as old
from scripts.recount_shuowen_context_loss import OUT, MODES


def main(producer_pin):
    producer = OUT.with_name("shuowen_context_loss")
    codh.checked_file(producer / "result.json", producer_pin)
    prior = json.loads((producer / "result.json").read_bytes())
    ours = json.loads((OUT / "result.json").read_bytes())
    a = OUT / "rows.jsonl.gz"
    b = producer / "rows.jsonl.gz"
    codh.checked_file(a, ours["rows_sha256"])
    codh.checked_file(b, prior["files"][b.name])
    codh.check(prior["native_sha256"] == ours["native_sha256"], "Different predictions")
    err = {}
    counts = {}

    def close(k, x, y, limit=1e-8):
        delta = abs(x - y)
        codh.check(delta <= limit, f"{k} disagreement")
        err[k] = max(err.get(k, 0), delta)
        counts[k] = counts.get(k, 0) + 1

    for r, p in zip(old.read_jsonl(a), old.read_jsonl(b), strict=True):
        codh.check(
            all(
                r[k] == p[k]
                for k in (
                    "id",
                    "group",
                    "split",
                    "ordinal",
                    "target_png",
                    "fit_context",
                    "unseen_keys",
                )
            )
            and len(r["tail_positions"]) == p["tail_cells"]
            and len(r["unseen_positions"]) == p["unseen_cells"],
            "Different source or reference",
        )
        for m in MODES:
            u, v = r["states"][m], p["scores"][m]
            codh.check(
                all(u[k] == v[k] for k in ("physical", "literal", "free_unseen"))
                and u["png"] == p["answer_pngs"][m],
                "Different free decision",
            )
            close("opening_bits", u["bits"], v["bits"])
            close("length_bits", u["length_bits"], v["length_bits"])
            for x, y in zip(u["glyph_bits"], v["glyph_bits"], strict=True):
                close("glyph_bits", x, y)
    for s in ("dev", "test"):
        ref = prior["splits"][s]
        us = ours["split"][s]
        for k1, k2 in (
            ("families", "available"),
            ("body_cells", "body_cells"),
            ("outside_body_vocab", "unseen_cells"),
            ("distinct_outside_body_vocab", "unique_unseen"),
            ("universal_only_bits", "universal_only_bits"),
            ("universal_only_cells", "universal_only_cells"),
            ("fit_contexts", "exact_context_from_fit"),
        ):
            codh.check(ref[k2] == us[k1], k1)
        for m in MODES:
            y = ref["modes"][m]
            x = us["laws"][m]
            for k in ("total_bits", "bits_per_cell", "bits_per_family"):
                close("aggregate_bits", x[k], y[k])
            close(
                "non_tail_length_and_glyph_bits",
                x["length_and_empirical_bits"],
                y["empirical_support_plus_length_bits"],
            )
            if m != "ordered":
                x, y = us["ordered_vs"][m], ref["ordered_vs"][m]
                close("paired_mean", x["mean_bits_saved"], y["mean_bits_saved"])
                for left, right in zip(x["interval"], y["interval"], strict=True):
                    close("paired_limits", left, right)
                codh.check(
                    x["changed_pngs"] == y["changed_free"], "Different transition count"
                )
    stamp = dict(
        producer_sha256=producer_pin,
        producer_ledger_sha256=codh.file_hash(b),
        recount_sha256=codh.file_hash(OUT / "result.json"),
        recount_ledger_sha256=codh.file_hash(a),
        checks=counts,
        max_absolute_differences=err,
        code_sha256=codh.file_hash(Path(__file__)),
    )
    dest = OUT / "comparison.json"
    dest.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
    print(codh.file_hash(dest), err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--producer-sha256", required=True)
    main(p.parse_args().producer_sha256)
