# Which source occurrence teaches a word-image writer?

A definition writer can print the same word by generating its word image or by copying it from several source positions. A target image supervises their **combined** probability. Let \(g\) be the probability of copying, \(C\) the sum of conditional pointer probabilities over all matching source positions, and \(G\) the conditional generator mass for that word. The target probability is \(P=gC+(1-g)G\). EOS has a generator address. The source pointer addresses actual nonblank words. The writer fixes the word separators when it renders the answer. [Production writer](../ilm/derivative_mask_writer.py) · [Kernel-checked proofs](../formal/ilm_theory/IlmTheory/DefinitionSurface.lean)

## Credit for a repeated word

For a supported target with positive mass, the derivative of the negative log likelihood with respect to the copy-gate logit is \(g-gC/P\). The second term is the posterior probability that copying produced this particular target. For either branch, let \(w\) denote its gate probability, \(A\) its total conditional probability of the target, and \(p_j\) the conditional probability of one address. The derivative with respect to that address's logit is

\[
  \frac{wA}{P}p_j -
  \frac{w p_j}{P}\,\mathbf 1\{j\text{ renders the target}\}.
\]

Each matching occurrence receives credit proportional to its probability. A branch that cannot render the target has zero address gradients on that example, while the gate can still learn. The proof differentiates the normalized probability after a shift of one logit, including the effect on every other matching address. Training clips probabilities below \(10^{-30}\) before taking the log, so the derivative there is zero. The release audit checks both the training target calculation and the inference distribution. [Training objective](../scripts/train_derivative_mask_writer.py) · [Prior result on identifiable route statistics](../formal/ilm_theory/IlmTheory/OpeningChoice.lean)

## Finding a maximum surface

Keep every distinct copied surface and every surface tied for the largest gated generator mass. This set contains **all** pooled maximizers. An uncopied winner receives only its generator mass, while every competing surface receives at least its generator mass. The rule preserves EOS and the writer's lowest-ID tie break provided all exact ties are retained. Production computes the full distribution. The proof concerns finite real scores. The replay records disagreements with float32 explicitly. [MAP proof](../formal/ilm_theory/IlmTheory/DefinitionSurface.lean) · [FIT-only audit registration](definition_surface_pool_audit_protocol.md)

No fixed number of top addresses suffices. Consider \(n>2\) copy addresses of weight one for a single off-bank word and \(m\) generator addresses of weight two for distinct surfaces. Normalize by \(n+2m\). Every generator address outranks every copy address, but the word shared by the copies wins. Its mass is \(n/2\) times the winning atom's surface mass. With one generator address the absolute probability loss from selecting an atom tends to one as \(n\) grows. The construction allows arbitrarily many addresses across writers. The registered motor has a finite source cap. [Finite family](../formal/ilm_theory/IlmTheory/DefinitionSurface.lean) · [Source and length limits](derivative_mask_writer_protocol.md)

## Which target words can appear before EOS?

Fix the source and the predicted number of slots \(L\), which includes a slot for EOS. For a reference with \(n\) word occurrences, let \(m\) count occurrences whose image is either in the generator bank or available anywhere on the source. Repeated target words count separately and may reuse the same address. The minimum unit word-edit distance over every supported stopped sequence is

\[
  n-\min(m,L-1).
\]

Any edit alignment at distance \(d\) has a common subsequence of at least \(n-d\) words. That subsequence fits in the available content slots and contains only supported reference occurrences. Deleting unsupported occurrences and taking the first \(L-1\) remaining words attains the bound. EOS first gives the empty sequence, including when \(L=1\). Exhaustion without EOS fails the stopping requirement. A particular model's scores and irreversible slot commitments can further restrict the sequences it emits. This bound measures native word edits to one reference wording. Alternative definitions can express the whole sense with different words. [Edit proof](../formal/ilm_theory/IlmTheory/DefinitionSurface.lean) · [Common-subsequence lemma](../formal/ilm_theory/IlmTheory/DictionaryThreshold.lean)
