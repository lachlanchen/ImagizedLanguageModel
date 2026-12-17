# How much must an answer move?

[Lean source](../formal/ilm_theory/IlmTheory/QuestionChange.lean) · [Scoped audit](evidence/question_change/axioms.txt) · [Training implementation](../RadialSpacesLearning/research/question_change/student.py) · [Experiment](../RadialSpacesLearning/evidence/stream-v1/question-change/student.md)

A reader sees one passage twice. Suppose its score for each possible answer is the sum of a location effect and a question effect. Both questions will sort the locations the same way. Even a large change in the state of the question can be useless for selecting the right place on the page.

## A sharp requirement on the score field

Let $x_i,y_i$ be the two pre-normalization scores at candidate $i$ on the same set of legal passage intervals. Put $d_i=x_i-y_i$, $z_i=d_i-\bar d$ and $E=\sum_i z_i^2$. If the two questions prefer distinct intervals $i,j$ over each other by margins of at least $m\ge0$, then

$$
2m\le (x_i-x_j)+(y_j-y_i)=z_i-z_j,
\qquad
2m^2\le E .
$$

Indeed $(z_i-z_j)^2\le2(z_i^2+z_j^2)$. The factor two cannot be increased. On two locations with scores $(m,0)$ and $(0,m)$ the energy is exactly $2m^2$. The result uses no assumption about the construction of the scores. If one question has multiple valid answers, apply it to the two winning addresses when each is required to beat the other. A large energy alone cannot identify the correct addresses.

## A target for learning

Apply the same centering channel by channel to the hidden state of the passage. On the sampled sites, $z$ vanishes exactly when that channel can be written as a common page signal plus a question-specific constant. Adding an arbitrary page vector at each site and an arbitrary constant per question leaves the field unchanged. The identity

$$
\sum_i(d_i-c)^2=E+n(\bar d-c)^2
$$

shows that centering removes the best question-only offset in squared error. For the two questions this is a complete test for additive separability on the chosen sites. A repeated site carries its multiplicity in the empirical mean. The training model uses up to 32 instructor-selected anchors. It gathers each anchor after the corresponding question, removes the mean within the pair, and tries to predict the projected change of a larger text reader. A linear map on an additive hidden state can only predict the zero field. The score bound concerns final scores over common intervals. It cannot be read as a bound on a nonlinear output from a sample of hidden states.

## Protecting the reference answers

For a question with acceptable address set $G$, normalize both networks on its complement $E'$ after combining routes to identical physical answers. With temperature already included in student logits $x$ and instructor weights $u$, the auxiliary loss is

$$
\sum_{i\in E'}u_i\left(\log\sum_{j\in E'}e^{x_j}-x_i\right).
$$

The last two theorems show that any change to accepted logits leaves this expression invariant, as does adding a common constant to every remaining logit. The denominator includes legal alternatives without instructor mass. When all instructor mass is on the accepted set, the implementation gives zero auxiliary loss. The [tests](../RadialSpacesLearning/research/question_change/test_student.py) exercise empty complements, coincident routes, multiple accepted answers, gradients, reversed pairs and unequal question widths. The primary likelihood and assignment losses still depend on accepted answers. Shared parameters can change all the logits.

All nine public statements were checked separately in Lean 4.12. The receipt records their axiom dependencies. These are finite exact-real claims. They establish neither numerical precision of a GPU execution nor an improvement in reading accuracy.
