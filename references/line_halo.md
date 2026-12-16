# How far to read past the edge of a tile

A line reader needs the neighbours of a mark even when the mark falls at a memory boundary. This design uses the **smallest number of independent detector calls** that works for every local rule with the same receptive field. One call fits 1,024 input columns in a fixed 4 MiB WebAssembly memory. The full application also needs its writer, compressed assets, decoded pixels and host arrays.

The bound applies after whole-line normalization. A single global decision about neighbouring peaks follows reassembly. Cropping the original page into independent pictures before estimating scale, contrast, lines or peak conflicts would change the problem.

## Result

Use zero-based output indices. Let \(n\) be the number of stride-two sites in an even-width band of \(2n\) pixels. If \(n>0\), the least possible number of independent calls, each supplying a consecutive interval of outputs, is

\[
 k_{\min}=\max\bigl(1,\lceil(n-23)/489\rceil\bigr).
\]

We require identical results for every rule of radius 23 and every input, including the correct padding. A previous call cannot supply hidden features to the next. An algorithm with a cache of intermediate features, a larger buffer or a guarantee about specific weights can have a different bound.

| Pixels in the line | Earlier calls | Current calls | Earlier sites computed | Current sites computed |
|---:|---:|---:|---:|---:|
| 514 | 2 | 1 | 270 | 257 |
| 1,024 | 2 | 1 | 536 | 512 |
| 1,026 | 3 | 2 | 550 | 536 |
| 2,002 | 4 | 2 | 1,073 | 1,024 |
| 2,048 | 4 | 3 | 1,096 | 1,070 |
| 32,768 | 64 | 34 | 17,896 | 17,143 |

The earlier scheme kept 256 output sites per tile with up to 12 extra sites on either side. On the last line of the table, repeated sites fall from 1,512 to 759 (49.8%). Total evaluated sites fall by 4.21%. The table counts work. It gives no wall-clock speedup or reading score.

## Why the two margins differ

Represent a feature map by a row of vertical columns. Each column can contain any vector. A missing column carries the padding flag. A stride-\(s\), radius-\(r\) map is local when two windows agree up to translation over the entire interval \(s i-r,\ldots,s i+r\) and therefore yield the same result at their centres. When the next stride-one operator has radius \(q\), the composite radius is at most \(r+s q\). A pointwise operation adds nothing. A skip connection takes the larger of its branches' radii.

The [trained network](../RadialSpacesLearning/radial/ilm/line_net.py) starts with stride two and radius one. Four convolutions of horizontal width three add eight pixels. Three residual blocks of two convolutions each add twelve more. This gives 21 pixels for the optical digits. The location head adds two, giving 23 for both heads together. All vertical operations occur inside a column. Evaluation-mode affine normalizations are local.

For an output \(i\), the largest required window is \([2i-23,2i+23]\), inclusive. A tile containing sites \([a,b)\) reads pixels \([2a,2b)\). When both sides are interior, the two edge constraints are

\[
 2a\le 2i-23,\qquad 2i+23<2b.
\]

The first requires \(i-a\ge12\). The second requires \(b-1-i\ge11\). At a true edge the local padding agrees with full-line padding. Necessity follows by choosing a rule that reads just the most distant required real column on the missing side. A constant row of present columns suffices because missing and present columns differ.

## Sharpness and construction

Call the number of required output sites \(n\). After \(j\) independent calls, either \(n\le489j+23\) or the consecutive prefix covered so far ends at or before \(489j+12\) (exclusive). For the induction step, in the second case the next crop starts at zero or at least twelve sites back from that frontier. Its left endpoint is at most \(489j\). It can span at most 512 sites. Reaching the right edge bounds \(n\) by \(489(j+1)+23\). Otherwise eleven sites must remain unused at that edge, bounding the next frontier by \(489(j+1)+12\).

For attainment, start at zero and read at most 512 sites. Keep the right edge if the line ends there. Otherwise keep 501 output sites on the first call, then move the crop by 489 sites each time. Every interior seam uses 23 shared sites. This also gives the exact work count \(n+23(k_{\min}-1)\).

## Proof and execution checks

[LineHalo.lean](../formal/ilm_theory/IlmTheory/LineHalo.lean) proves the local composition and residual laws, the two radii, exact reassembly for an arbitrary downstream consumer, the two sharp edge conditions, the frontier invariant and the attainable bound. The [scoped Lean 4.12 audit](evidence/line_halo/axioms.txt) lists all 17 declarations. The proof concerns column maps satisfying the stated hypotheses. The WebAssembly compiler, floating-point kernels and loaded parameters are checked separately.

The [browser implementation](../RadialSpacesLearning/radial/offline/line_scan.js) uses the construction above. The [independent checks](../RadialSpacesLearning/tests/line_scan_check.cjs) enumerated 281,968 windows over all 16,384 positive supported even widths. They checked the count, clipping, bounds, work and absence of holes. On 16 numerical fixtures, including the 512, 1,001 and 1,490 site boundaries, the optimized, differently tiled and available single-call WebAssembly arrays matched bit for bit. The largest absolute deviation from untiled PyTorch was \(1.72\times10^{-5}\) over coordinates and symbol logits. Four printed fixtures had 162 centres. Their normalized pixels, cuts, optical decisions and three working views matched. A blank page was rejected. The [complete-page protocol](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/student/browser/reader/protocol.md) separates these checks from language assessment.

To replay the numerical checks from the EquiSymbol directory with Clang, wasm-ld or rust-lld, Node and the primary trained assets available, run

```sh
python -m pytest -q -s tests/test_line_scan.py tests/test_line_pen.py
```
