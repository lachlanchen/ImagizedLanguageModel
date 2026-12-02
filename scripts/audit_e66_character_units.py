"""Check the literal character spans underlying the registered E66 token losses."""

from hashlib import sha256
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e66_workstation"
OUT = ROOT / "references/evidence/e66_character_units.json"


def audit():
    if OUT.exists():
        raise FileExistsError(OUT)
    text = (WORK / "heldout.txt").read_text()
    tok = AutoTokenizer.from_pretrained(WORK / "tok", local_files_only=True)
    encoded = tok(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    assert len(text) == 2_000_000 and len(ids) == len(offsets)

    def decode(seq):
        return tok.decode(
            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    all_ratio = len(text) / len(ids)
    rows = [json.loads(s) for s in (WORK / "plain/log.jsonl").read_text().splitlines()]
    assert rows[-1]["trained_seconds"] >= 7200
    report = dict(
        source=sha256(text.encode()).hexdigest(),
        tokenizer_revision=json.loads((WORK / "input.json").read_text())[
            "tokenizer_revision"
        ],
        original_log=sha256((WORK / "plain/log.jsonl").read_bytes()).hexdigest(),
        all_characters=len(text),
        all_tokens=len(ids),
        all_chars_per_token=all_ratio,
        complete_exact_decode=decode(ids) == text,
        spans={},
    )
    for name, start, end, metric in (
        ("full", 1, 65536, "network"),
        ("paired", 1 + (65535 // 2), 65536, "network_second_half"),
    ):
        lo, hi = offsets[start][0], offsets[end - 1][1]
        cut_left = offsets[start - 1][1] > lo
        cut_right = offsets[end][0] < hi
        exact = decode(ids[start:end]) == text[lo:hi]
        # Offsets include the resident characters; at most one is shared with each neighbour at a byte split.
        lengths = [hi - lo - int(cut_left) - int(cut_right), hi - lo]
        if not exact and not (cut_left or cut_right):
            raise ValueError(
                f"Noninvertible text in {name}; inspect normalization before assigning a length."
            )
        if not cut_left:
            assert len(decode(ids[:start])) == lo and decode(ids[:start]) == text[:lo]
        if not cut_right:
            assert decode(ids[:end]) == text[:hi]
        ratios = [n / (end - start) for n in lengths]
        scale = [all_ratio / r for r in reversed(ratios)]
        report["spans"][name] = dict(
            start_token=start,
            end_token_exclusive=end,
            start_character=lo,
            end_character_exclusive=hi,
            shared_boundary=[cut_left, cut_right],
            exact_decode=exact,
            character_count=lengths,
            scale=scale,
            plain_curve=[
                dict(
                    step=r["step"],
                    seconds=r["trained_seconds"],
                    registered=r["bits_per_character"][metric],
                    exact_or_interval=[
                        r["bits_per_character"][metric] * v for v in scale
                    ],
                )
                for r in rows
            ],
        )
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for name, s in report["spans"].items():
        print(
            name,
            s["character_count"],
            s["shared_boundary"],
            s["exact_decode"],
            s["scale"],
            s["plain_curve"][-1],
        )


if __name__ == "__main__":
    audit()
