# What can a longer answer still repair?

A translator can finish a correct phrase and recover a stopping credit. It can also repeat the same mistake for another hundred characters. How much could extra space possibly help if the characters already on the page stay fixed?

The [protocol](https://github.com/lachlanchen/EquiSymbol/blob/main/evidence/stream-v1/page-encoder/writing/glyph-law/completion/protocol.md) concerns character F scores on a normalized reading of actual output images. This is an evaluation with access to the reference. A serving decoder has no such information.

## A ceiling from occurrences

Case-fold the reading and the reference and join whitespace-separated words by one space. Hold the first normalized string fixed as a prefix. Consider windows of $k$ code points, with $1\le k\le\min(6,R)$ and $R$ the normalized reference length. An empty reference scores zero. A prefix of length $L$ plus $n$ new code points gives $u_k(n)=\max(0,L+n-k+1)$ windows against $t_k=R-k+1$ in the reference.

Write $a_x$ and $t_x$ for the prefix and reference counts of window type $x$. At least $E^0_k=\sum_x(a_x-t_x)_+$ output occurrences are wasted forever. There is an additional loss each time a window straddles the join and its fixed initial fragment cannot begin any remaining reference occurrence. For the $j$th new character this fragment is the last $k-j$ old characters when $1\le j<k$ and $L\ge k-j$. A type remains only if $t_x>a_x$. Let $E_k(n)$ add the impossible crossings through character $n$ to $E^0_k$.

For each type, if any new crossing of that type is impossible, all its reference occurrences have already been used. Thus the additional losses count separate occurrences even when they have the same spelling. If $m_k$ occurrences match after clipping, then $m_k+E_k(n)\le u_k(n)$ and $m_k\le t_k$. The order score therefore satisfies

$$
\frac{5 m_k}{u_k(n)+4t_k}
\le \frac{5\min(t_k,u_k(n)-E_k(n))}{u_k(n)+4t_k}
\le \frac{5t_k}{5t_k+E^0_k}.
$$

For example, after writing `ab` against `aba`, writing `a` can complete every order. After writing `aa`, even the first pair is irrecoverable. A high ceiling need not be attainable. Several newly credited windows could require different characters in the same position.

## A finite calculation for arbitrary suffixes

Every order shares a single final length. For order $k$ use the horizon

$$
H_k=\max(k-1,\ t_k+E_k(k-1)-(L-k+1)).
$$

At $H=\max_k H_k$ every possible crossing has occurred and each numerator in the middle expression has reached its maximum. All denominators increase thereafter. Maximize the average over the integers $0$ through $H$ inclusive. The resulting ceiling permits immediate termination and even suffixes outside the model's alphabet. It excludes revisions to the earlier reading and gives no extra credit to answers that have already ended. An output invalidated by a control stays invalid.

[Eight Lean results](../formal/ilm_theory/IlmTheory/CompletionBound.lean) establish the count inequalities and the reduction of an arbitrary completion to a common length at most $H$ under the stated horizon conditions. The [standalone kernel audit](evidence/completion_bound/axioms.txt) covers just this module. String normalization, formation of counts and the search program are separate. The [implementation](https://github.com/lachlanchen/EquiSymbol/blob/main/research/glyph_law/completion/bound.py) scans windows and spends reference occurrences in order. An [independent check](https://github.com/lachlanchen/EquiSymbol/blob/main/research/glyph_law/completion/independent.py) uses tuples, multiset differences and rational arithmetic over the larger range $0$ through $R+2\min(6,R)$. This covers the horizon since the old excess is at most $\max(0,L-k+1)$ and at most $k-1$ crossings are possible.
