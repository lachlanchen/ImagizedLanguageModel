# What fixed spelling features change in the masked word writer

The genuine and reassigned spelling matrices permit exactly the same set of effective prototype tables. In the fitted writer each word has a free residual row. Write its matrix as $R$, the fixed spelling features as $F$, and the shared bias-free linear projection as $B$ in right-multiplication convention. The input lookup and output classifier both use $H=R+FB$. For any replacement features $Q$, choose $R'=H-QB$. This preserves $H$ exactly over the reals. With the rest of the state fixed, every deterministic refinement, tie decision, stopping choice and native rendering is then identical. The argument holds for arbitrary replacement features of the given shape. [Implementation](../ilm/visual_lm/word_run_translation.py) · [Lean proof](../formal/ilm_theory/IlmTheory/WordPrototype.lean)

Spelling can still change learning. Let $G$ be the total upstream derivative with respect to $H$, including its use at both input and output. Under the Frobenius inner product, the parameter derivatives are $G$ and $F^\top G$. Simultaneous ordinary gradient descent on the two parameters at rate $\eta$, with $F$ fixed, gives

$$
\Delta H=-\eta (I+FF^\top)G.
$$

A derivative on row $j$ alone changes that row with multiplier $1+\lVert F_j\rVert^2$ and changes each other row $i$ with multiplier $F_i\cdot F_j$, in both cases times the negative learning rate. Reassigning spelling rows moves the associated couplings between word identities. The terminal feature row is zero, so its own multiplier is one and its cross-word coefficients are zero.

The matched fits start with identical trainable tensors. Changing $F$ at fixed initial $R,B$ can already change the initial effective table. During training, AdamW applies parameter-wise moment estimates and decoupled weight decay, after gradient clipping in this implementation. The displayed update is exact for simultaneous Euclidean SGD. It does not reconstruct the fitted AdamW trajectory or assign a measured effect to initialization, coupling or Chinese context. [Fit audit and optimizer receipts](evidence/word_translation_training_audit/README.md)

The terminal files give 25,872 rows including EOS, 385 fixed feature coordinates and 128 prototype coordinates. Reassigning the actual feature rows and compensating with a temporary residual reproduced the genuine table within $5.96\times10^{-8}$ in float32. On a synthetic float64 objective using both input lookup and tied output scores, autodiff recovered both parameter derivatives and the full SGD table update to a maximum absolute residual of $6.25\times10^{-16}$. The verification reads weights and performs algebra on scratch tensors. It uses no held translation or additional fit. [Numerical receipt](evidence/word_prototype/verification.json) · [Verification code](../scripts/verify_word_prototype.py)
