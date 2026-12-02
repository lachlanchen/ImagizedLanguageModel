"""Verify the original and native-glyph book runs and write their public aggregate receipt."""

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
TIMES = ROOT / "artifacts/book_bitmap_controls"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def elapsed(value):
    seconds = 0.
    for field in value.split(":"):
        seconds = 60 * seconds + float(field)
    return seconds


def main():
    dest = EVIDENCE / "dictionary_stream_v1/book_bitmap_control.json"
    if dest.exists():
        raise FileExistsError(dest)
    runs = {
        "pixel": EVIDENCE / "dictionary_stream_v1/mixer_comparator_pixels.json",
        "strict": EVIDENCE / "dictionary_stream_v1/mixer_comparator_ink_only.json",
        "five": EVIDENCE / "word_graph_v1/mixer_comparator.json",
        "bank_char": EVIDENCE / "word_graph_v1/mixer_bank_char.json",
        "bank_pixel": EVIDENCE / "word_graph_v1/mixer_bank_pixel.json",
    }
    old_model = json.loads((EVIDENCE / "dictionary_stream_v1/fit.json").read_bytes())["after"]["total"]
    five_model = json.loads((EVIDENCE / "word_graph_v1/language.json").read_bytes())["after"]
    stats, bitmap_inputs, native_masks = {}, [], []
    for name, path in runs.items():
        r = json.loads(path.read_bytes())
        dictionary = name in ("pixel","strict")
        neural = old_model if dictionary else five_model
        matched_count = neural.get("n", neural.get("scored"))
        expected = 348396 if name == "five" else matched_count
        assert expected == r["eligible_held_glyphs"]
        assert r["transcribed_latin_letter_views"] == (name not in ("strict","bank_pixel"))
        predicts_ink = dictionary or name == "bank_pixel"
        assert r["signs_are"] == ("bitmaps of printed cells" if predicts_ink else "character codes")
        assert set(r["arms"]) == {"plain", "field"}
        if dictionary:
            audit = r["bitmap_audit"]
            assert sum(row["positions"] for row in audit["by_source"].values()) == audit["all"]["positions"] == expected
            assert abs(sum(row["positions"]*row["uniform_alias_bits"] for row in audit["by_source"].values())/expected - audit["all"]["uniform_alias_bits"]) < 1e-10
            bitmap_inputs.append((audit, r["signs"], r["training_signs"]))
        if "optical_bank" in r:
            mask = r["optical_bank"]
            native_masks.append(mask)
            for field,value in (("original",348396),("bank",348406),("added",10),("removed",0),("unseen_bank_shape",3)):
                assert sum(v[field] for v in mask["per_source"].values()) == value
            assert mask["sha256"] == sha(ROOT/"models/dictionary_stream/alphabet.npy")
        correction = r.get("bitmap_audit",{}).get("all",{}).get("uniform_alias_bits",0.)
        if name == "bank_pixel":
            correction = r["optical_bank"]["uniform_escape_cost_bits"]
        times = (TIMES / (name+".time")).read_text()
        assert re.search(r"Exit status: 0\s*$", times)
        wall = elapsed(re.search(r"Elapsed \(wall clock\) time .*?: ([\d:.]+)", times)[1])
        kib = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",times)[1])
        assert 0 < wall <= 45*60 and kib < 10*1024**2
        stats[name] = dict(source=path.relative_to(ROOT).as_posix(), sha256=sha(path), positions=expected,
                           recurrent=neural["bits"] if matched_count == expected else None, frozen_field=r["arms"]["field"]["frozen"]["bits_per_eligible_glyph"],
                           frozen_plain=r["arms"]["plain"]["frozen"]["bits_per_eligible_glyph"],
                           lift_correction=correction, lifted_field_from_rounded=r["arms"]["field"]["frozen"]["bits_per_eligible_glyph"]+correction,
                           wall_seconds=wall, max_rss_kib=kib)
    assert bitmap_inputs[0] == bitmap_inputs[1]
    assert len(native_masks)==2 and native_masks[0] == native_masks[1]
    hashes = {p:sha(ROOT/p) for p in (
        "references/dictionary_bitmap_control_protocol.md", "scripts/score_dictionary_stream_with_mixer.py", "ilm/mixer.py",
        "scripts/etym/dictionary_parts.py", "artifacts/dictionary_stream_v1/corpus.json", "artifacts/word_graph_v1/corpus.json",
        "references/evidence/word_graph_v1/language.json", "references/evidence/dictionary_stream_v1/fit.json",
        "formal/span_list/PrintedAliasScore.lean", "references/five_book_optical_mask_protocol.md", "models/dictionary_stream/alphabet.npy")}
    dest.write_text(json.dumps(dict(runs=stats, inputs=hashes, optical_bank=native_masks[0], scripts_by_run={"original_three":"1be46447", "bank_char":"17d8315b", "bank_pixel":"344927ce"}, corpus_geometry=bitmap_inputs[0][0],
                            score_precision="Each original mixer endpoint was rounded to four decimal places."),indent=2)+"\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
