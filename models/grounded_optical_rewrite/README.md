# Grounded optical rewrite

This editor accepts grayscale pages of words laid out in 32-pixel glyph cells. It replaces a run of up to four whole word images when independent ASSET training sentences support the same replacement. At each position it takes the longest admitted match. It copies all other word images and advances past the replacement without editing it again. An unchanged page retains its layout.

The fitted archive, `rules.zip`, contains the source and replacement glyph runs, their image hashes, the supporting group IDs and the total replacement votes for each admitted pattern. The frozen dictionary passage selector is a separate model. It selects an interval from the pictured entry in response to the fixed pictured explanation question. Both etymology arms use that same interval. [Passage reader](../visual_reason_passage/README.md)

## Model license and attribution

The fitted ASSET-derived optical rules and stored word images are provided under Creative Commons Attribution–NonCommercial 4.0 International. They were derived by aligning and counting local replacements in ASSET by Fernando Alva-Manchego, Louis Martin, Antoine Bordes, Carolina Scarton, Benoît Sagot and Lucia Specia (ACL 2020). The example pages and human simplifications used to fit the rules are kept in the private archive. [License](LICENSE) · [ASSET paper](https://aclanthology.org/2020.acl-main.424/) · [Pinned ASSET source](https://github.com/facebookresearch/asset/tree/9d659040d0d8942dbc4cd65cf357563b43fd9ab4)

## Rebuild

From the repository root, the following command retrieves the validation files and license at the registered upstream revision. Each file is checked against its pinned SHA-256 before being used. Existing matching files can be reused.

```sh
python3 -B - <<'PY'
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

manifest = json.loads(Path("references/evidence/grounded_optical_rewrite/upstream.json").read_bytes())
dest = Path("data/asset_valid")
dest.mkdir(parents=True, exist_ok=True)
for name, record in manifest["files"].items():
    path = dest / name
    if path.exists():
        payload = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/facebookresearch/asset/{manifest['commit']}/{record['upstream']}"
        with urlopen(url) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"Unexpected bytes for {name}")
    if not path.exists():
        path.write_bytes(payload)
PY
```

Use a fresh checkout for a rebuild. Alongside the validation inputs, it needs the repository's natural-reason rasterizer and fonts, the local joined etymology data, the checked development edit cards and the contextual selector weights. From that checkout run

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -u -m scripts.fit_grounded_optical_rewrite
```

The runner orders casefolded, whitespace-normalized source groups by SHA-256 of the prefix `ink-rewrite-1|` and the group text. The first four fifths supply the training data. A longest matching-block alignment identifies eligible replacements in each of ten human references. Each group contributes one vote per distinct replacement. A rule needs three supporting groups and at least 70% of the eligible replacement votes for its source pattern. Insertions, deletions and replacements with more than four words on either side contribute no votes.

The remaining validation groups form a local held-out evaluation. Training used part of the official validation partition, so coverage here describes the local split. The official ASSET test partition is outside this experiment. A changed image records an edit. Its fidelity, grammaticality and value as a rewording require separate assessment. [Registered protocol](../../references/grounded_optical_rewrite_protocol.md)

## Inference on an image

Use a pictured sentence with aligned 32-pixel cells and whitespace-separated word runs. For a dictionary page, supply the fixed pictured etymology question to select the passage first.

```sh
python -m scripts.rewrite_pictured_sentence --input sentence.png --output rewritten.png
python -m scripts.rewrite_pictured_sentence --input dictionary-page.png \
  --question models/paired_reason_revision/examples/henid/question.png --output explanation.png
```

The reader credited 13 of 24 revised general sentences as faithful, grammatical reformulations. The editor changed one word on the sixteen etymology pages. [Masked evaluation and training vote recount](../../references/grounded_optical_rewrite_result.md)
