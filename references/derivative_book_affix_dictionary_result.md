# Which signed English affixes have an addressed book meaning?

The lookup recovered nine affixes with English component meanings in Jin’s bilingual affix dictionary. Seven occur as the supplied affix on **356 of 7,754 FIT requests**, across 335 families. This falls short of the registered threshold of 12 different affixes covering at least 200 requests. In the count writer’s smaller FIT fold, restricting both requests and supporting witnesses to admitted families leaves **five affixes on 121 of 6,139 requests**. The source does not qualify for a separate writer comparison. [Registration](derivative_book_affix_dictionary_protocol.md) · [Coverage by affix](evidence/derivative_book_affixes/coverage.json)

| Source evidence | Different supplied affixes, original FIT | Requests, original FIT | Different supplied affixes, writer FIT | Requests, writer FIT |
|---|---:|---:|---:|---:|
| Signed component with a book-addressed graph meaning | 9 | 381 | 6 | 138 |
| Component with a directly attached English gloss in the cited original cell | 7 | 356 | 5 | 121 |
| Graph and original cell give identical wording for the same component | 2 | 200 | 0 | 0 |

Of the 698 original term–component edges, 267 paths continue to a book-addressed component meaning. The latter divide into 232 root paths, 26 prefix paths and nine suffix paths. None has the explicit role of base or free morpheme. The 35 affix paths lead to 11 distinct marked spellings and 11 graph meanings tagged English. At nine addresses, the bilingual Jin table directly gives English wording for the requested component. Six preserve the graph’s sequence of English words with different punctuation, and two preserve its wording exactly. In the remaining case, the graph wording for *intro-* occurs in the explanation of *intra-*. The same entry separately defines *intro-* in its second quotation. The loader uses that quotation. Two other entries discuss *super-* and *amphi-* by comparison with another spelling. They supply no independently attached English quotation for those two keys under this screen. One reader checked these attachments. [Earlier book-overlap audit](derivative_fit_book_overlap_result.md) · [Entry and cell addresses](evidence/derivative_book_affixes/coverage.json)

The nine directly supported keys are *apo-*, *eu-*, *intro-*, *post-*, *syn-*, *-en*, *-ism*, *-ize* and *-less*. Only eight original FIT requests use a covered prefix, compared with 348 using a covered suffix. Four of the 356 requests also have that affix explicitly attached to their own derivative head in the verified paths. The other 352 receive a transferable component cue. Looking up an exact supplied base exposes 19 distinct base-spelling–affix links. On zero FIT requests does such a link identify the request’s own supplied affix. A base lookup answers which attested affix that **base word contains**. It supplies neither the base’s complete definition nor the meaning of the new derivative. [Lookup verification](evidence/derivative_book_affixes/verification.json)

### Local lookup

With the authorized local shelf, run `taskset -c 5 python -m scripts.prepare_derivative_book_affixes` on an available CPU (replace `5` as needed). The preparation authenticates the source files and writes a private, owner-readable dictionary under `artifacts/derivative_book_affixes/`. In the example below, each returned record carries the original component wording, its exact cell offsets, both graph edges and the supporting FIT families. An unavailable or unsigned key returns an empty tuple. The family filter limits the evidence visible to an inner-fold writer. [Loader](../scripts/etym/derivative_book_affixes.py) · [Preparation](../scripts/prepare_derivative_book_affixes.py)

```python
from scripts.etym import definition_count_data, derivative_book_affixes

dictionary = derivative_book_affixes.load()
groups = {row["group"] for row in definition_count_data.train()}
affix_cues = dictionary.lookup("-en", fit_groups=groups)
base_components = dictionary.for_base("apogee", fit_groups=groups)
```

The final preparation used one CPU, took 0.65 seconds and peaked at 71.8 MiB RSS. A fresh preparation reproduced the dictionary bytes. A separate lookup check recovered all nine original cell substrings and both sets of family and request counts. The published files contain coordinates, hashes and counts. Book text stays on the local shelf. The audit used only FIT row identifiers, family IDs and the supplied head, base and affix. It involved no model fit, target comparison or opening of the original DEV or TEST definition stores. [Verification code](../scripts/verify_derivative_book_affixes.py)
