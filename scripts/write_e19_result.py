"""Write references/contextual_reading_result.md from the frozen E19 result."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "references/evidence/e19_contextual_reading/result.json").read_text())
s, c = r["pages"]["seal"], r["pages"]["clerical"]


def pct(x):
    return f"{100 * x:.1f} %"


def iv(d, scale=100, unit=" pts"):
    return f"{scale * d['mean']:+.1f}{unit} [{scale * d['lo']:+.1f}, {scale * d['hi']:+.1f}]"


rows = "\n".join(
    f"| {name} | {pct(s[k]['accuracy'])} | {pct(c[k]['accuracy'])} |"
    for k, name in (("shape_alone", "Shape alone (E17)"), ("context_alone", "Context alone"), ("shape_and_context", "**Shape and context**"),
                    ("shape_and_context_true_history", "Shape and context, true earlier text")))
bits = "\n".join(
    f"| {name} | {s[k]['bits']:.3f} | +{s[k]['minus_modern']['mean']:.2f} [{s[k]['minus_modern']['lo']:.2f}, {s[k]['minus_modern']['hi']:.2f}] | {c[k]['bits']:.3f} | +{c[k]['minus_modern']['mean']:.2f} |"
    for k, name in (("shape_alone", "Shape alone"), ("context_alone", "Context alone"), ("shape_and_context", "**Shape and context**")))
d = r["decisions"]
text = f"""# E19: reading an old script with shape and context together (result)

**Combined by Bayes' rule, shape and context read {pct(s['shape_and_context']['accuracy'])} of the characters of a seal-script page and {pct(c['shape_and_context']['accuracy'])} of a clerical page. Each source alone reads about 3 %. The page is still read {s['shape_and_context']['minus_modern']['mean']:.2f} bits per character worse than its modern form, so the 1-bit bar is missed again.**

[Protocol, registered after E17 and before any code](contextual_reading_protocol.md) · evidence: [`result.json`](evidence/e19_contextual_reading/result.json) · code: [`scripts/e19_contextual_reading.py`](../scripts/e19_contextual_reading.py) · theorems: `shape_and_context_ge_shape`, `reading_stays_below` in `Decoding.lean`

Nothing was trained. The recogniser is E17's; the prior is the frozen E14 count system; one number, β, was chosen on development text ({s['beta']:g} for seal, {c['beta']:g} for clerical).

## Endpoint 1: share of re-rendered characters read correctly

| Reader | Seal page | Clerical page |
|---|---:|---:|
{rows}

| Paired difference | Seal | Clerical |
|---|---|---|
| Shape and context − shape alone | {iv(s['shape_and_context_minus_shape_alone'])} | {iv(c['shape_and_context_minus_shape_alone'])} |
| Shape and context − context alone | {iv(s['shape_and_context_minus_context_alone'])} | {iv(c['shape_and_context_minus_context_alone'])} |

**Registered decision: context reads what shape alone cannot: {"yes" if d['context_reads_what_shape_cannot'] else "no"}.**

## Endpoint 2: the frozen memory scoring the page as read

| Reader | Seal: bits per character | above the modern page ({s['modern_page_bits']:.3f}) | Clerical: bits | above modern |
|---|---:|---|---:|---:|
{bits}

**Registered decision: a modern memory reads a seal page within 1 bit: {"yes" if d['modern_memory_reads_seal_page'] else "no"}.**

## Reading

* Neither source can read alone. The recogniser's first choice is right for about one character in thirty. The memory, predicting from its own guesses with no image, has nothing to hold on to and is right as rarely.
* Together they are worth about seven times either. The memory narrows the candidates to a few dozen, and among those the recogniser's weak evidence is often enough.
* With the true earlier text as context the reader is right about twice as often. About half of the errors that remain are therefore the reader's own mistakes fed back as context. Accuracy in and accuracy out are tied by a monotone map, and the reader settles at its fixed point.
* The recogniser is the limit. Even with perfect context it is right less than half the time, so a better page reading needs a better channel: more images per character, the 64-pixel store in place of 32-pixel cells, and training on signs in running inscriptions.

## Run record

* Reading is greedy and sequential; windows are decoded in parallel and the pass is repeated until the symbol carried into each window stops changing, for at most four passes. Carried symbols still changing at the last pass: seal {s['shape_and_context']['carried_still_changing']}, clerical {c['shape_and_context']['carried_still_changing']} of 4,096.
* β was chosen on the first {r['dev_targets_for_beta']:,} development targets, a prefix of the development stream, to stay inside the time budget.
* The first run was lost to a machine restart after the seal page's development settings had finished. Those five accuracies were kept from its log, rounded to four decimals; everything else was recomputed. The dense prior reproduces E14's frozen target bits to {r['prior_check_max_abs_bits']:.0e} bits.
"""
(ROOT / "references/contextual_reading_result.md").write_text(text)
print("written", len(text))
