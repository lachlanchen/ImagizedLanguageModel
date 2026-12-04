"""Count the actual training co-occurrences available for each held opening position."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from scripts.etym.qualify_shuowen_usage import PUNCT
from scripts.fit_seal_radical_writer import digest, encoded
from ilm.shuowen_context_reader import cue_features


def rows(path):
    return [json.loads(line) for line in gzip.open(path)]


def main():
    from scripts.etym import qualify_shuowen_usage as src

    root = Path("references/evidence")
    counts_file = Path("models/shuowen_context_reader/counts.json.gz")
    loss_file = root / "shuowen_context_loss/rows.jsonl.gz"
    if (digest(counts_file) != "062db7386c8ba9b081806915b6d8cacaf3e96c2bc492fe19259d0849c12ef65c"
            or digest(loss_file) != "06e997038eb7561a7cd17c6f0f169153fc70a01753c1fe13669cd4dc12df45a0"):
        raise ValueError("Changed original score or training counts")
    observed = json.loads(gzip.decompress(counts_file.read_bytes()))["features"]
    lex = json.loads((root/"shuowen_usage_data/glyphs.json").read_bytes())
    noncontent = {v["key"] for c,v in lex.items() if c in src.STOP or c in PUNCT}
    scores = {r["id"]:r for r in rows(loss_file)}
    result = {}
    for split in ("dev","test"):
        native = rows(root / "shuowen_context_reading" / (split+".emissions.jsonl.gz"))
        counts, bits = Counter(), defaultdict(float)
        for row in native:
            score = scores[row["id"]]
            for i, key in enumerate(score["keys"]):
                j = min(i,3)
                features = list(cue_features(row["arms"]["ordered"]["state"]["context_keys"]))
                bag = {b for b,p in features if b in observed and key in observed[b][j]}
                positioned = {b for b,p in features if p in observed and key in observed[p][j]}
                if not positioned <= bag:
                    raise ValueError("Positioned observation lacks bag observation")
                delta = score["scores"]["image"]["glyph_bits"][i] - score["scores"]["ordered"]["glyph_bits"][i]
                if not bag and delta > 1e-12:
                    raise ValueError("Unobserved cue gained target mass")
                primary = ("no_cooccurrence" if not bag else "content_cooccurrence" if bag-noncontent
                           else "only_function_or_punctuation")
                counts[primary] += 1
                bits[primary] += delta
                counts["any_positioned"] += bool(positioned)
                counts["any_content_positioned"] += bool(positioned-noncontent)
        result[split] = dict(counts=dict(counts),ordered_minus_image_bits_saved=dict(bits))
    out = root/"shuowen_context_loss/cue_support.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_bytes(encoded(dict(post_assessment=True,splits=result,counts_sha256=digest(counts_file),
                                 loss_sha256=digest(loss_file), code_sha256=digest(__file__)))+b"\n")
    print(result,digest(out))


if __name__ == "__main__":
    main()
