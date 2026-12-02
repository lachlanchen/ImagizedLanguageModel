# Frozen clause-split operations and ranking

This specification applies to both arms of the [registered training comparison](visual_clause_split_protocol.md). It precedes training and held inference.

## Membership and alignment

Take the first 100,000 distinct training TSV rows in release order after excluding any casefolded, whitespace-normalized source in tune column one. Row identity hashes the full unmodified training row without its line ending. Different revisions of the same source can enter the cohort, but each normalized source family contributes at most one vote to a particular key or operation. Ineligible selected rows occupy their places. Report missing delimiters, empty sentences, word limits, unsupported or empty word ink, alignment limits and context failures.

Use the released whitespace tokenization and the repository's 32-pixel glyph renderer. Intern SHA-256 digests of word-image bytes, and compare full ink on a digest alias. The break is a distinct structural symbol. Source and combined answer each have at most 100 visible words, excluding the break. First take the longest equal optical prefix, then the longest nonoverlapping equal suffix. Each flank must retain at least three words. Admit a changed source middle of zero to eight words and a target middle of at most twelve items, including exactly one break.

## Learned operations

For each eligible alignment generate every combination of zero, one or two adjacent literal anchors on each side. A key comprises the left anchors, consumed source words and right anchors. Omit the empty key. The literal action emits the exact target middle. The referent arm admits the same literal actions plus one bound alternative per eligible alignment when available.

For a bound alternative, look only after the break inside the target middle. Match a contiguous one- to four-word target phrase against the 32 source words immediately preceding the splice. The span ends at or before the splice and contains at least one run two glyph cells wide or wider. Prefer the longest phrase, then the earliest target position, then the nearest matching source start. If the selected span starts at word zero, bind to the beginning of the source; otherwise store its negative start offset relative to the splice. Both address modes enforce the same 32-word lookback at inference. Replace only that target phrase with the copy instruction. All emitted variable ink comes from the supplied page.

A key's denominator is the number of distinct source families contributing an eligible training alignment to that key. An action needs support from at least two such families and at least one quarter of this denominator. A copy action additionally needs at least two distinct observed copied ink phrases across supporting families. Multiple revisions within one family alone cannot establish this variation.

## Ranking, backoff and stopping

Consider all applicable keys at all splices, including insertion sites, that leave at least three original words on each side. Reject a candidate whose copy address is out of bounds, whose result exceeds 100 words, or whose two sentences would be empty. Rank candidates in descending order of (1) total matched words including consumed words and anchors, (2) the smaller of the two anchor lengths, (3) the exact support fraction, (4) the supporting family count, and (5) use of a bound copy. Resolve remaining ties by earliest splice, then lexicographically smallest canonical JSON serialization of the key and action using optical SHA-256 identities. Shorter matches therefore provide backoff when a more specific operation cannot run. No frequency, language-model or punctuation reranking follows selection.

Apply at most one operation. The unmatched prefix and suffix retain their original word ink. A successful call returns two lists of word images. Abstention returns one list containing the original runs. The two arms share the scan, support and ranking criteria. The literal arm omits bound candidates. No target, transcription table or spelling enters inference.
