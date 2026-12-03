"""Recount canonical opening action fibres directly from the pinned WikiSplit training release."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.etym import prepare_clause_splice as data

ROOT = data.ROOT
BANK = ROOT / "references/evidence/clause_opening_availability/bank.json"
LOCATORS = data.PUBLIC / "train.locators.jsonl.gz"
PROTOCOL = ROOT / "references/visual_opening_choice_protocol.md"
RESULT = ROOT / "references/evidence/visual_opening_choice_training/census.json"
ESTIMATOR = ROOT / "references/visual_opening_choice_estimator.md"
BAND_INK = "7d284d82f3b1c789c17baf5c6fb11058da18fc86d218fbe5d89ad17aa9ff79c6"
HALF = 32768


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_page(source, left, right, dot, bank, counts, multiplicities, literal_votes):
    """Condition on the registered longest suffix, retaining every earlier source address."""
    counts["pages"] += 1
    cut = len(left) - 1
    if not 0 < cut < len(source) or source[:cut] + (dot,) != left:
        counts["no_exact_cut"] += 1
        return None
    counts["exact_cut"] += 1

    # Enumerate resume positions in increasing order; slicing compares full native word keys.
    for resume in range(cut, len(source)):
        retained = len(source) - resume
        if retained <= len(right) and source[resume:] == right[-retained:]:
            break
    else:
        counts["no_legal_suffix"] += 1
        return None
    opening = right[:-retained]
    width = len(opening)
    copies = sum(source[i:i + width] == opening for i in range(resume - width + 1)) if width else 0
    if not width or copies:
        counts["previous_exact_copy_or_empty_selection"] += 1
        if width:
            counts["previous_selection_nonempty_copy"] += 1
    if retained < 3 or 2 * retained < len(right):
        counts["insufficient_suffix"] += 1
        return None

    counts["sufficient_resume"] += 1
    has_bank = bool(width and opening in bank)
    if not width:
        cell = "empty"
    elif copies:
        cell = "both" if has_bank else "copy_only"
    else:
        cell = "bank_only" if has_bank else "neither"
    if has_bank:
        literal_votes[bank[opening]] += 1 if copies else 2
    counts[cell] += 1
    multiplicities[cell, copies] += 1
    counts["matching_copy_addresses"] += copies
    if copies > 1:
        counts["multiple_copy_addresses"] += 1
    if width and not copies and any(source[i:i + width] == opening for i in range(len(source) - width + 1)):
        counts["span_occurs_only_outside_legal_prefix"] += 1

    # Earlier availability work allowed any sufficient resume. Count what changing
    # this convention adds, without changing this study's canonical labels.
    if cell == "neither":
        for bank_width in range(width + 1, min(4, len(right) - 3, len(right) // 2) + 1):
            if right[:bank_width] in bank:
                counts["bank_only_at_shorter_sufficient_suffix"] += 1
                break
    return opening


def summarize(counts, histogram, literal_votes):
    c = counts
    selected = c["sufficient_resume"] - c["neither"]
    sure = c["copy_only"]
    compatible = sure + c["both"]
    unique = sum(n for (cell, k), n in histogram.items()
                 if k + int(cell in ("bank_only", "both", "empty")) == 1)
    cells = ("empty", "copy_only", "bank_only", "both", "neither")
    if (sum(c[key] for key in cells) != c["sufficient_resume"]
            or c["pages"] != c["no_exact_cut"] + c["exact_cut"]
            or c["exact_cut"] != c["no_legal_suffix"] + c["insufficient_suffix"] + c["sufficient_resume"]):
        raise ValueError("incomplete page partition")
    votes = dict(unavailable=2*c["neither"], empty=2*c["empty"], copy=2*sure + c["both"],
                 bank=sum(literal_votes.values()))
    if sum(votes.values()) != 2*c["sufficient_resume"] or votes["bank"] != 2*c["bank_only"] + c["both"]:
        raise ValueError("opening vote conservation failed")
    return dict(votes_in_half_units=votes, bank_half_votes_by_frozen_index=[literal_votes[i] for i in range(256)],
                pages=c["pages"], exact_cut=c["exact_cut"], sufficient_resume=c["sufficient_resume"],
                exclusions={k: c[k] for k in ("no_exact_cut", "no_legal_suffix", "insufficient_suffix", "neither")},
                canonical_cells={k: c[k] for k in cells},
                exact_opening_supervision=selected, exactly_one_matching_action=unique,
                multiple_matching_actions=selected-unique, multiple_copy_addresses=c["multiple_copy_addresses"],
                matching_copy_addresses=c["matching_copy_addresses"],
                matching_copy_addresses_by_page_type={cell: {str(k): n for (t, k), n in sorted(histogram.items()) if t == cell}
                                                      for cell in cells},
                feasible_nonempty_copy_count=[sure, compatible],
                feasible_nonempty_bank_count=[c["bank_only"], c["bank_only"] + c["both"]],
                bank_disabled_reference_ceiling_on_selected=compatible+c["empty"],
                bank_disabled_errors_or_abstentions_on_selected_at_least=c["bank_only"],
                errors_or_abstentions_with_full_action_set_on_sufficient_at_least=c["neither"],
                span_occurs_only_outside_legal_prefix=c["span_occurs_only_outside_legal_prefix"],
                bank_only_at_shorter_sufficient_suffix=c["bank_only_at_shorter_sufficient_suffix"],
                previous_exact_copy_or_empty_selection=c["previous_exact_copy_or_empty_selection"],
                previous_selection_nonempty_copy=c["previous_selection_nonempty_copy"])


def recount():
    pins = {LOCATORS: "78c42b62dcb4f9f1efb414fae880c7daf94a01eaa5c3ce3ed754bb4e86cea096",
            BANK: "5ce903cd1c6d0a1a71bbd95be67a598405c50aede4380521d2626d37565340bf",
            ESTIMATOR: "f6057057c25d459124b6d3b0fc30e144a7c59ff003d11881159ea36dbe2a08b3",
            PROTOCOL: "03a77e8e861bd5a48dab7d8d41ff4b3d33e3869df8eddbd2aabe65f5aaa85264"}
    if any(sha(p) != h for p, h in pins.items()):
        raise ValueError("changed training locator, opening bank or registration")
    raw = data.pin_release("train.tsv.zip")
    entries = json.loads(BANK.read_bytes())["entries"]
    keys = [tuple(bytes.fromhex(x) for x in e["words_sha256"]) for e in entries]
    if len(set(keys)) != 256 or keys[0] != ():
        raise ValueError("invalid frozen bank")
    bank = {key: i for i, key in enumerate(keys) if key}
    votes = [Counter(), Counter()]
    counts, hist = [Counter(), Counter()], [Counter(), Counter()]
    first_freq, first_id = Counter(), {}
    dot = data.word_digest(".")
    for ordinal, (loc, s, targets) in enumerate(data.released_rows("train", LOCATORS)):
        half = ordinal // HALF
        if loc["source_ink"] == BAND_INK:
            raise ValueError("excluded development band page in training")
        words = [tuple(map(data.word_digest, text.split())) for text in (s, *targets)]
        if [sha256(b"".join(w)).hexdigest() for w in words] != [loc["source_ink"], *loc["target_inks"]]:
            raise ValueError(f"release and native word images differ at {loc['id']}")
        opening = count_page(*words, dot, bank, counts[half], hist[half], votes[half])
        if half == 0 and opening is not None and len(opening) <= 4:
            first_freq[opening] += 1
            first_id.setdefault(opening, (ordinal + 1, loc["id"]))
    if [c["pages"] for c in counts] != [HALF, HALF]:
        raise ValueError("incomplete training halves")
    ranked = sorted((k for k in first_freq if k), key=lambda k: (-first_freq[k], first_id[k][0]))
    if keys != [(), *ranked[:255]] or any(
        (e["pages"], e["first_ordinal"], e["first_id"]) != (first_freq[k], *first_id.get(k, (None, None)))
        for e, k in zip(entries, keys, strict=True)
    ):
        raise ValueError("frozen bank differs from independent raw prefix reconstruction")
    return dict(protocol="visual_opening_choice_protocol.md", raw_training_release=raw,
                sha256={str(p.relative_to(ROOT)): h for p, h in pins.items()},
                audit_sha256=sha(Path(__file__)), raw_rows_verified=2*HALF, excluded_band_ink_sha256=BAND_INK,
                renderer_ink_check="All three ordered word-digest sequences checked against each training locator.",
                frozen_bank_entries_reproduced=len(keys), bank_construction=summarize(counts[0], hist[0], votes[0]),
                subsequent_training=summarize(counts[1], hist[1], votes[1]), all_training=summarize(sum(counts, Counter()), sum(hist, Counter()), sum(votes, Counter())))


if __name__ == "__main__":
    import os

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    result = recount()
    body = json.dumps(result, indent=2) + "\n"
    if RESULT.exists() and RESULT.read_text() != body:
        raise SystemExit("training census differs from the published receipt")
    if not RESULT.exists():
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(body)
    print(json.dumps(result["all_training"], indent=2))
