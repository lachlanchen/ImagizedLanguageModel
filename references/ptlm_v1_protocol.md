# Page-tilted local memory writer (PTLM v1): registered protocol

Registered 29 November 2026, before any data preparation, fitting or evaluation. This is the decisive experiment of [the ILM theory](ilm_theory.md) §7. The hardware is one 4-core CPU container with 15 GB RAM; no GPU was available, so sizes are smaller than in §6 of the theory. Every comparison below is run inside this experiment on the same fresh books, so the arms stay matched.

## Observed failure and the one bounded change

On 64 held books the consecutive visual writer beat a three-word count model on targets already on the page (935 vs 640 of 2,493). It lost on absent targets (210 vs 668 of 6,723), and its successive successes were independent (coherence κ = 0.98). The change: replace the additive copy-or-spell output with a **multiplicative correction of a deployed visual-run memory**, $q\propto b\,e^{r}$, where $b=(1-\varepsilon)q_0+\varepsilon s$. The correction $r$ reads the pictured page through an order-preserving run code. Its page use is measured against a page-blind twin.

## Data

* **Source:** LAMBADA training shard `train-00000-of-00002.parquet` at revision `5953bd97664b64b95754f299b2309ecfbfbe81b9` (SHA-256 `903493579c4f687f8d01b4270eac6e3dd50593ea4c58561137b13e772311ff0c`). It holds 1,331 distinct novels, 83.8 M letter runs.
* **Books previously used by any registered experiment:** the 913 shard indices listed in `references/evidence/**/data.json` (passage selector v1: 864; causal book words v1: 48; plus one). They may be used only as count memory, never as held or tilt-training books.
* **Split:** sort books by `sha256("ptlm-v1/" + text_sha256)`.
  * **H (held, 64 books):** the first 64 never-used books.
  * **T (tilt training, 240 books):** the next 240 never-used books.
  * **M (memory, 640 books):** the first 640 of all remaining books in the same order.
  * H, T and M are disjoint. Nothing in H is touched before evaluation.
* **Units:** the text is rendered by the deployed `Print` face and read by `Print.scan`. A run is a maximal sequence of letter cells. The separator after a run is the smallest non-zero mark class in the gap (1 `.!?`, 2 quotes, 3 `;`, 4 `,`, 5 `:`, 6 `-`, 7 other), or 0 for blank. Because clean print is injective, runs and separators are computed from the text by the same rule. A unit test checks this agreement against actual rendering and scanning.
* **Examples:** a page of P = 192 runs followed by a segment of S = 32 runs. Targets are the segment runs at positions 3–31 (29 per example), each predicted from everything before it. Windows are non-overlapping and placed at uniformly random offsets with fixed seeds: 60 per T book (14,400 examples) and 48 per H book (3,072 examples, 89,088 targets).
* **Present / absent:** a target is *present* if its exact run occurs anywhere in its history (page plus earlier segment runs), and *absent* otherwise.

## Model

* **Visual-run memory q₀:** interpolated Kneser–Ney over runs, contexts of up to 3 runs (order 4), discount 0.75 at every order, built on M only. The tilt is trained against this same memory on T, which M does not contain, so training and test conditions match: no self-inclusion.
* **Spelling route s:** interpolated absolute-discount letter 5-gram (26 letters + end symbol) on M occurrences. It is positive on every string.
* **Base:** b = 0.98 q₀ + 0.02 s.
* **Reader:** a CNN encodes each letter's 32×32 cell into a 48-d code. A run encoder (positional, two 1-D convolutions, masked mean and max) gives 96-d run codes; there are no word-identity embedding rows. A causal 2-layer transformer (d = 96, 4 heads) reads the segment and cross-attends to the page's run codes in every layer.
* **Candidates C:** the top continuations under q₀ (24 each at orders 4, 3 and 2, plus the 32 most frequent runs) and every distinct run in the history.
* **Correction:** $r(y)=\langle W_uh,W_ve(y)\rangle/\sqrt d+w^\top\phi(y)$. Here $e(y)$ encodes y's rendered cells, and φ holds log b, log q₀, log s, page presence and count, segment presence and count, recency, idf and length.
* **Restricted normalisation:** q(y) = b(y)e^{r(y)}·b(C)/Σ_C b e^{r} on C, and q(y) = b(y) elsewhere. This preserves support (`tilt_support`, `mixture_novel_bound`).
* **Separator head:** an 8-way head predicts the separator after each run. During self-fed writing the motor feeds back the predicted separator, so the feedback identity (`exact_self_fed_iff`) is not broken by construction.

## Arms

| Arm | Description |
|---|---|
| A | base b only, no learning |
| B | page-aware tilt (true page) |
| C | page-blind twin: the page is replaced by a page from a different book, in training **and** test (fixed derangement); everything else identical |

B and C share the initial weights (seed 20261129), batch order, 2 epochs, batch size 32, AdamW (lr 2×10⁻³, cosine, weight decay 0.01), updates and wall-clock ceiling (75 minutes each on 4 threads).

Comparators:
* the **local count rule** of the earlier experiments: the most frequent continuation of the longest suffix of up to 3 runs seen at least 3 times in M, else the most frequent run;
* the argmax of q₀;
* the **released visual writer** (`models/optical_passage_selector/intact`), run on the same held windows with its own 96-run input, if it runs on CPU within 30 minutes.

## Endpoints (book bootstrap, 64 books, 2,000 resamples, 95 % intervals)

1. **Primary:** mean log-loss of C minus B on absent targets, in nats per target. By `optimal_gap`, this measures page information used on words the page does not contain.
2. Exact top-1 next-run accuracy on all, absent and present targets, for A, B, C, the count rule, and the released writer when available.
3. Teacher-forced conditional accuracy P(next correct | current correct) and coherence κ = P(2nd | 1st)/P(1st).
4. Self-fed writing from segment position 16: exact first, two- and three-run prefixes, with predicted separators fed back.
5. **Referent edits:** windows whose target is a rare run (idf above the M median) that appears at least twice in the page but nowhere in the last 3 runs. Every page occurrence is replaced with another rare run of the same length class from a different held book. The correct answer then becomes the substitute. Measure both-correct pairs. A predictor that reads only the last 3 runs scores 0 (`blind_no_both_correct`).
6. **Balanced COPA (dev, 500 original–mirror pairs):** mean log-probability per run of each alternative after "premise because/so", minus the same after the connector alone. Measure both-correct pairs and flips.
7. **LAMBADA test (5,153 passages):** exact final run from the full passage, for passages whose final word is a single letter run.

## Decision rules (fixed now)

**Success** requires all of:
* the endpoint-1 lower bound is above 0.02 nats per target;
* B minus A on absent exact match has a lower bound above 0;
* B is at least as good as the count rule on all-target exact match (point estimate);
* κ for B is above 1.

Referent-edit both-correct B − C > 0 is required for any claim of context-dependent use. COPA is reported with no threshold.

**Abandon the page tilt** if the endpoint-1 upper bound is below 0.02 nats per target. In that case report any B − A gain as lexical-memory engineering. The next change is then to the representation (entity and state tracking), not the objective.

If B loses to A on absent targets, report it unchanged. No checkpoint selection, no change of criteria, no rerun with other seeds unless every arm is rerun and all runs are reported.

## Outputs to preserve

* every prediction and log-loss per target (compressed arrays);
* the self-fed outputs rendered to original PNG pixels by the deployed motor;
* 128 free 30-run continuations per arm with provenance labels (copied from the page, from memory, newly spelled);
* the fitted weights (safetensors), training logs, wall-clock time and exposures;
* the data receipt with every hash.

The memory tables are rebuilt deterministically from the pinned shard and are not committed.
