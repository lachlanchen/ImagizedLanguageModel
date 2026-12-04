"""Exact sparse greedy choice for the frozen definition count tables."""
from collections import defaultdict
from time import perf_counter

from ilm.definition_count import BASE, EOS, ESCAPE, FIRST_SLOT, HEAD, NEXT, Model


class CountGroup:
    """Root literals at one count, indexed by decreasing escape probability."""
    def __init__(self, count, words, escape):
        self.count = count
        ordered = sorted(words,key=lambda w:(-escape[w],w))
        self.escape = [escape[w] for w in ordered]
        self.prefix_min = []
        least = ordered[0]
        for w in ordered:
            least = min(least,w)
            self.prefix_min.append(least)

    def representative(self, base, top):
        # Distinct escape values can give the same rounded total. All top ties
        # form an initial interval, whose lexical minimum was precomputed.
        terms = self.escape
        if len(terms)==1 or base+terms[1]<top:
            return self.prefix_min[0]
        if base+terms[-1]==top:
            return self.prefix_min[-1]
        lo,hi = 1,len(terms)-1
        while lo+1 < hi:
            mid = (lo+hi)//2
            if base+terms[mid]==top:
                lo = mid
            else:
                hi = mid
        return self.prefix_min[lo]


class SparseModel(Model):
    """Same load, choose, generate and predict API as Model, using the same files."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        started = perf_counter()
        self._root = self.tables[b"",()]
        self._escape = {word:ESCAPE * 2 ** logp for word,logp in self.open_cache.items()}
        self._root_negative = []
        self._root_literal = {}
        by_count = defaultdict(list)
        for order,(action,n) in enumerate(self._root.counts.items()):
            if action < 0:
                self._root_negative.append((action,order,n))
            else:
                word = self.words[action]
                self._root_literal[word] = (order,n)
                by_count[n].append(word)
        self._groups = [CountGroup(n,words,self._escape) for n,words in by_count.items()]
        self.index_seconds = perf_counter()-started

    def _root_challenger(self, weight, scale):
        best, winner = -1.,None
        for group in self._groups:
            base = (weight*group.count)*scale
            top = base+group.escape[0]
            if top < best:
                continue
            word = group.representative(base,top)
            if top > best or word < winner:
                best, winner = top,word
        return winner

    def choose(self, roles, state):
        parts,scale = self.distribution(roles,state)
        root,weight = parts[0]
        if root is not self._root:
            return super().choose(roles,state)
        addresses = {BASE:roles.base,HEAD:roles.head,EOS:None}
        addresses.update((FIRST_SLOT-i,w) for i,w in enumerate(roles.gloss))
        following = roles.following(state[1])
        if following is not None:
            addresses[NEXT] = roles.gloss[following]

        # Reconstruct root aliases in precisely the order of the stored actions,
        # including a literal lying between two matching copy addresses.
        collisions = defaultdict(list)
        for a,order,n in self._root_negative:
            if a in addresses:
                collisions[addresses[a]].append((order,n))
        scores = {}
        for w,contributions in collisions.items():
            literal = self._root_literal.get(w)
            if literal is not None:
                contributions.append(literal)
                contributions.sort()
            mass = 0.
            for _,n in contributions:
                mass += weight*n
            scores[w] = mass

        # All other touched literals have at most one root action. Retain each
        # non-root table's original traversal order and binary64 additions.
        for table,coef in parts[1:]:
            for a,n in table.counts.items():
                if a >= 0:
                    w = self.words[a]
                elif a in addresses:
                    w = addresses[a]
                else:
                    continue
                if w not in scores:
                    lit = self._root_literal.get(w)
                    scores[w] = weight*lit[1] if lit is not None else 0.
                scores[w] += coef*n
        challenger = self._root_challenger(weight,scale)
        for w in (self.best_glyph,challenger):
            if w is not None and w not in scores:
                lit = self._root_literal.get(w)
                scores[w] = weight*lit[1] if lit is not None else 0.

        winner = None
        best = scores.get(None,0.)*scale
        for w,raw in scores.items():
            if w is None:
                continue
            extra = self._escape.get(w)
            if extra is None:
                extra = ESCAPE * 2 ** self.open_log(w)
            probability = raw*scale+extra
            if probability>best or probability==best and winner is not None and w<winner:
                best,winner = probability,w
        return winner
