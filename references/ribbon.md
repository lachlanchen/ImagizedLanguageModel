# Reading a page through one strip

A page contains lines that may have unrelated neighbours in the camera batch. If each convolution sees the last mark on the preceding line as part of its own left context, an apparent saving in compute has changed the reading problem. The [camera](https://github.com/lachlanchen/EquiSymbol/blob/b9c7f995/equisymbol/ribbon.py) keeps a narrow inactive region at each break. A [separate timing comparison](https://github.com/lachlanchen/EquiSymbol/blob/ad022d5f/evidence/stream-v1/ribbon/protocol.md) measures whether this representation helps when the input starts as a compressed page.

## Width and depth

Pad every input line to the common width 2w that the ordinary camera uses. Append two zero columns. The first horizontal step is two, so the centres of line j fall at 2(i + (w + 1)j) for i from zero to w − 1. Either neighbour is within the same line or in its one-column exterior. The next field has w active positions per line and one inactive position.

At each later layer keep the inactive site at zero. Each linear or nonlinear operation at a live centre uses that centre and at most its two neighbours. It therefore sees the same arguments as a convolution on an isolated line. A column can be a vector containing all heights and channels and an identity path across a residual block. All registers carried across an inactive column must stay zero, as happens for a zero skip, a clamped residual and SiLU at zero. The last 1 × 1 prediction has no horizontal communication and its inactive output is discarded. The result concerns the camera. Attention across actual source lines remains possible in the language model.

The required gap is independent of depth. Under this stride schedule, spatial storage at the input increases from 2wn to 2(w + 1)n columns for n lines, before allocation to a device bucket. Padding wider buckets costs extra memory and arithmetic. The practical hypothesis is that doing the work in a few recorded calls saves more time than those additional columns and multiplications cost.

## Checked scope

The [Lean source](../formal/ilm_theory/IlmTheory/Ribbon.lean) proves the index calculation, the initial equality including exterior pixels, the single-layer and whole-stack invariants, and equality under an arbitrary subsequent read of a line. The last result exhibits a biased first layer followed by a left shift. With no internal mask the shift returns one at the leftmost site of an all-zero row, while the isolated camera returns zero.

The [kernel report](evidence/ribbon/axioms.txt) covers these six declarations in isolation. A proof for a stencil with deterministic scalar arithmetic gives no upper bound on rounding drift between two different CUDA programs. Input decompression, automatic line finding and the predicted optical class also require end-to-end tests. The [tests](https://github.com/lachlanchen/EquiSymbol/blob/b9c7f995/tests/test_ribbon.py) check six actual camera shapes, identical neighbouring representations after replacing the middle line, invalid shapes, signed address recovery and rejection of speed improvements with changed evidence.
