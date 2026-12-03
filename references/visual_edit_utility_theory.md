# What a predicted edit gain measures

For a page with original sentence $o$, let $R$ be the set of human reference surfaces and $c$ one of the writer's proposed surfaces. The paired label is $1[c\in R]-1[o\in R]$. An edit earns $+1$ when it recovers a match, $−1$ when it destroys one, and zero when both surfaces match or both miss. Its conditional mean $g(c)$, given the evidence available when choosing, is the probability that the edit matches minus the probability that the original matches. The two indicators can be dependent. Keeping has gain exactly zero under every reference distribution. The finite expectation in Lean also equals the earlier selector's gain with the switch always on. [Protocol](visual_edit_utility_protocol.md) · [Lean statements and proofs](../formal/ilm_theory/IlmTheory/EditUtility.lean)

The restricted policy offers the original pointer winner as the only alternative to keeping. The full policy offers all distinct proposed alternatives. For either list, the formal choice rule keeps when the maximum predicted alternative gain is zero or negative, including when the list is empty. Otherwise it takes the first positive maximizer in proposal order.

**The regret bound is conditional on deployment accuracy.** Suppose every candidate on the current shortlist satisfies $|\hat g(c)-g(c)|\le\varepsilon$. Let $c^*$ maximize the true conditional gain on that list including identity, and let $\hat c$ be the action selected by the estimated gain. Then

$$
0 \le g(c^*)-g(\hat c) \le 2\varepsilon.
$$

One error of at most $\varepsilon$ can understate the oracle's value and another can overstate the selected action's value. The predicted value of the selected action is at least that of the oracle. Averaging over a finite normalized distribution of decision contexts preserves the bound. If all true alternative gains are nonpositive and the policy actually keeps, its gain and its regret are both zero. A valid reference absent from the shortlist is outside this comparison. [Pointwise and expected bounds](../formal/ilm_theory/IlmTheory/EditUtility.lean)

**A change in reference frequencies can reverse the decision.** Consider one visible context, one proposed edit and two possible reference sets. One set accepts only the edit and the other accepts only the original. If the former occurs with probability $3/4$ during calibration, the exact edit gain is $+1/2$. At deployment let its probability fall to $1/4$, with the same candidates and acceptance rules. The calibrated policy still edits, now losing $1/2$ in expected agreement relative to keeping. This construction is synthetic. The protocol's ridge fit and average calibration loss do not establish the uniform error premise on fresh article components. The registered fresh comparison measures exact agreement, and semantic fidelity requires its separate assessment. [Machine-checked counterexample](../formal/ilm_theory/IlmTheory/EditUtility.lean)
