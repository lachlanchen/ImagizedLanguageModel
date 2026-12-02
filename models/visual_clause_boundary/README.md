# Visual clause boundary writer

This writer selects the site of a literal edit using the full pictured source. All three arms allow the same edits. At each legal splice, the action with the best original literal rank supplies the two output groups. The full-source scorer changes only the choice among those sites. [Registered comparison](../../references/visual_clause_boundary_protocol.md)

## Preparation and training

From the repository root, run the CPU preparation with

```sh
python3 -B -u -m scripts.fit_visual_clause_boundary prepare
```

After both E66 endpoints and the registered endpoint replay finish, run the following command in the designated single GPU tmux session. The same command resumes after an interruption.

```sh
python3 -B -u -m scripts.fit_visual_clause_boundary train
```

Preparation verifies each of the 100,000 frozen WikiSplit training rows, reconstructs the optical alignments and records the descriptor bank, positions and epoch orders under `artifacts/visual_clause_boundary/training/`. The original word images are segmented into 32-pixel glyph cells. Each fixed descriptor contains three 8-by-8 mean-ink grids for the full word, its first glyph and its last glyph, followed by the word width. Cached indices retrieve these fixed descriptors during training.

The registered endpoint is epoch eight. A learned projection feeds seven symmetric residual convolutions with dilations from 1 to 64. A scalar score compares the contextual representations on either side of each splice. Cross-entropy trains over the legal source boundaries, including sites at which the literal bank has no action. The location-only prior uses 20 relative-position bins and one pseudocount per bin. One human revision determines each training label, so other valid splits may have different boundaries.

The GPU command locks the project GPU and E66 owner files and checks the endpoint replay receipt. An atomic checkpoint under `training/epochs/` retains the full network, AdamW state, RNG states, epoch history and training bindings. The next invocation recomputes an interrupted epoch from its preceding complete checkpoint. The final model is `boundary.safetensors`. The fit receipt records all eight orders, epochs, losses, elapsed times, hardware and final weight hash.

## Inference and supplied-boundary diagnostic

```python
from PIL import Image
from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter

writer = ClauseBoundaryWriter("models/visual_clause_boundary", "learned")
with Image.open("sentence.png") as page:
    groups, metadata = writer.answer(page)
    candidates = writer.proposals(page)
    groups_at_site, diagnostic = writer.answer_at(page, supplied_splice)
```

The arm is `"literal"`, `"position"` or `"learned"`. Each successful answer contains two lists of word-image bytes. Its JSON-serializable metadata includes the zero-based source-word `splice`, original literal decision, number of available sites, literal rank and scores. A source with no applicable proposal returns its original runs in one group with `split=false` and `splice=null`.

`proposals(page)` returns one dictionary per available site, sorted by original literal rank. Row zero is the baseline and is marked `literal_best=true`. Each row contains `splice`, `groups`, `literal_decision`, `literal_best`, `literal_rank`, `position_score` and `learned_score`. The last field is a raw logit for the learned arm and null for the other arms. Equal scores use the original literal rank. Every enumeration checks the baseline groups and decision against the original literal implementation.

`answer_at(page, supplied_splice)` returns the per-site winner regardless of its score. An unavailable supplied site returns one unchanged group and the reason `no_proposal_at_splice`. This lets an evaluation distinguish a boundary-selection error from a boundary where the literal bank supplies no edit.

The model directory contains its own pathname for the immutable optical operation bank, hard-linked to the verified parent bank on the shared workstation. Its source revisions come from Wikipedia contributors via WikiSplit (Botha et al., 2018). Derived model assets use CC BY-SA 4.0. [Parent model and attribution](../visual_clause_split/README.md) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

Run the released checkpoint on an aligned English sentence PNG from the repository root.

```sh
python3 -m scripts.split_pictured_sentence --arm learned --input sentence.png --output revision.png
```

On the first 32 fresh pictured Wikipedia sentences this endpoint produced 14 complete two-sentence revisions, compared with 11 for the local edit rule and six for a position prior. The single-core CPU median was 7.91 ms per encoded PNG input and output. Example inputs and complete native replies are in the reviewed pages archive. [Held assessment and hardware](../../references/visual_clause_boundary_result.md) · [Example PNGs](../../publication/ilm-nature/evidence/visual_boundary_reviewed_pages.zip)
