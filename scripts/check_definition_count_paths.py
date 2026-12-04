"""Exact rational checks of address pooling and the open-word law on a small page."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
import json
import math


def fixture():
    # Head and base coincide, two gloss positions repeat it and one literal can
    # paint it too. A high-weight out-of-range position must be discarded first.
    head = base = b"a"
    gloss = (b"a",b"a",b"b")
    tau, escape = Q(2,5), Q(1,64)
    glyph = {ord("a"):Q(2,3),ord("b"):Q(1,3)}
    target = (b"a",b"a",b"bb",None)

    def open_word(w):
        if not w:
            return Q(0)
        return tau*(1-tau)**(len(w)-1)*math.prod(glyph[c] for c in w)

    def atoms(state):
        last, pointer = state
        # Toy counts for two distinct reachable histories before valid-address conditioning.
        stops = 17 if last == "base" else 3
        actions = [("eos",None,stops),("base",base,4),("head",head,2),
                   ("next",gloss[pointer+1] if 0 <= pointer < len(gloss)-1 else None,1),
                   ("literal_a",b"a",3),("literal_b",b"b",5)]
        actions.extend((f"position{i}",w,2+i) for i,w in enumerate(gloss))
        actions.append(("position99",None,1000))
        valid = [(a,w,n) for a,w,n in actions if a=="eos" or w is not None]
        total = sum(n for _,_,n in valid)
        return [(a,w,(1-escape)*n/total) for a,w,n in valid]

    def next_state(state, word):
        _, pointer = state
        next_match = 0 <= pointer < len(gloss)-1 and gloss[pointer+1]==word
        first = gloss.index(word) if word in gloss else -1
        if word==base:
            role = "base"
        elif word==head:
            role = "head"
        elif next_match:
            role = "next"
        elif first>=0:
            role = f"position{first}"
        else:
            role = "literal_"+word.hex()
        return role, pointer+1 if next_match else first

    def walk(state, prefix, remember_hidden):
        if not prefix:
            return 1, Q(1)
        word, *rest = prefix
        options = [(a,p) for a,w,p in atoms(state) if w==word]
        if word:
            options.append(("open",escape*open_word(word)))
        paths, mass = 0, Q(0)
        for address, p in options:
            successor = next_state(state,word) if word else state
            if remember_hidden:
                successor = address,successor[1]
            n, q = walk(successor,rest,remember_hidden)
            paths += n
            mass += p*q
        return paths,mass

    state = ("start",-1)
    visible = Q(1)
    for word in target:
        surface = defaultdict(Q)
        for _,w,p in atoms(state):
            surface[w] += p
        assert sum(surface.values())+escape == 1
        visible *= surface[word]+escape*open_word(word)
        if word:
            state = next_state(state,word)
    paths, exact = walk(("start",-1),target,False)
    _, hidden = walk(("start",-1),target,True)
    assert visible==exact and hidden!=exact
    finite = sum(open_word(bytes(s)) for k in range(1,8) for s in product(glyph,repeat=k))
    tail = (1-tau)**7
    assert finite+tail==1
    assert open_word(b"a")>open_word(b"aa") and open_word(b"aa")>0
    # A material tie after escape: two raw 50-count aliases of a plus its
    # escape probability tie EOS, which had one more count before pooling.
    edge_mass = Q(1,64)*Q(1,2)*Q(1,2)
    tied = {None: (1-escape)*Q(101,252),
            b"a": (1-escape)*(Q(50,252)+Q(50,252))+edge_mass,
            b"b": (1-escape)*Q(51,252)+edge_mass}
    assert tied[None] == tied[b"a"] > tied[b"b"]
    assert min(tied,key=lambda w:(-tied[w],w is not None,w or b"")) is None
    return dict(eos_tie_after_escape=str(tied[None]), compatible_hidden_paths=paths, pooled_stopped_sequence=str(visible),
                explicitly_summed_stopped_sequence=str(exact), hidden_action_feedback_counterexample=str(hidden),
                open_word_mass_through_length_seven=str(finite), infinite_tail_mass=str(tail))


if __name__=="__main__":
    print(json.dumps(fixture(),indent=2))
