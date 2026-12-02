# Pictured subject writer

This writer uses the frozen literal clause splitter to propose a second sentence. An operation opens a subject slot only when its inserted middle begins the second sentence with the exact printed form of He, She, It or They. The pointer replaces that single word with original ink from a preceding source span. The splice, sentence boundary and remaining word images come from the literal decision. [Registered protocol](../../references/pictured_subject_pointer_protocol.md)

```python
from PIL import Image
from ilm.visual_lm.subject_pointer import PicturedSubjectWriter

writer = PicturedSubjectWriter("models/pictured_subject_pointer", "pointer")
with Image.open("sentence.png") as image:
    groups, metadata = writer.answer(image)
    if metadata["triggered"]:
        addresses, logits = writer.score_spans(image, metadata["splice"])
```

Use `"literal"` to return the original literal output or `"first"` to replace the same slot with the earliest two words available in the allowed lookback window. All three arms require this directory and its sibling `models/visual_clause_split/`. The pointer model checks the frozen parent's digest on load. Its parameters and optical feature definitions are shared across positions and spellings.

## Address and score interface

`score_spans(image, splice)` returns a pair of Python lists. Each element of `addresses` is an absolute, zero-based, half-open `(start, end)` tuple in source word-image units. The corresponding element of `logits` is a Python float giving the raw linear score before normalization. The routine works for any integer source boundary from zero through the word count, in any arm. At zero it returns two empty lists.

Addresses cover every contiguous span of one to four words in the 32 positions immediately before the splice, clipped at the beginning of the page. They are ordered by increasing start, then increasing width, giving at most 122 candidates. On a trigger the pointer arm selects the first maximum individual logit. Equal optical phrases at different addresses retain their own entries and scores.

`answer(image)` returns one or two sentence groups of word-image bytes and JSON-serializable metadata. The metadata fields are `arm`, `triggered`, `splice`, `source_words` (a count), `selected_span` (an absolute half-open pair or null) and `literal_decision` (the complete original decision). The literal arm records the trigger whenever the slot exists and leaves its selected span null. An abstaining literal decision has a null splice.

## Training and reproduction

The source rows are the frozen 100,000 WikiSplit training revisions used for the literal parent. For an eligible one-splice alignment, supervision uses the longest opening of up to four inserted words that matches an earlier span. All matching addresses receive positive status. This measures recovery of repeated opening ink. The revisions can include phrases that do not function as grammatical subjects.

The model minimizes the mean negative log of the total conditional probability assigned to the equivalent positive addresses, with L2 regularization. Every fitting row exposes every allowed candidate. Optical word and boundary-glyph hashes, printed lengths, capital-glyph matches, local context, source position, width and splice distance enter the shared linear score. Inference uses only pixels and learned weights.

To reproduce from the local training archive, parent training receipts and original renderer, run `PYTHONDONTWRITEBYTECODE=1 python3 -B -m scripts.fit_pictured_subject_pointer` in a clean checkout. The exact cohort, input hashes, supervision counts, optimization measurements and restoration checks are recorded in the fit receipt. The private training directory contains fit-row identities, equivalent positives and optical descriptors. [Fit receipt](../../references/evidence/pictured_subject_pointer/fit.json) · [Literal parent and WikiSplit attribution](../visual_clause_split/README.md)

The model derives from Wikipedia contributors' revisions in WikiSplit (Botha et al., 2018) and is distributed under CC BY-SA 4.0. [WikiSplit release](https://github.com/google-research-datasets/wiki-split/tree/80f5bddf42d1a68201b7b107ee4b8d86d82e9fde) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

For a native pictured sentence, run `python3 -m scripts.split_pictured_sentence --input sentence.png --arm pointer --output revision.png`. Use `--arm first` for the fixed-address comparator and `--arm literal` for the original writer. The comparison evaluates all three on identical source PNGs. [Outcomes and source-address failures](../../references/pictured_subject_pointer_result.md)
