"""Exact CTC mass certificates for a finite spelling list or a pruned prefix beam.

Inputs are nonnegative frame weights for blank, a, b, ...; row-normalization
uses their exact supplied binary values. No optical model or dictionary is loaded.
"""
from collections import defaultdict
import math
from numbers import Integral


def _integer_rows(weights):
    rows = []
    for frame in weights:
        ratios = []
        for weight in frame:
            if hasattr(weight, "item"):
                weight = weight.item()
            if isinstance(weight, Integral):
                numerator, denominator = int(weight), 1
            else:
                try:
                    numerator, denominator = weight.as_integer_ratio()
                except (AttributeError, OverflowError, ValueError) as exc:
                    raise ValueError("Expected finite numeric frame weights") from exc
            if numerator < 0:
                raise ValueError("Negative CTC weight")
            ratios.append((numerator, denominator))
        if not 2 <= len(ratios) <= 27 or rows and len(ratios) != len(rows[0]):
            raise ValueError("Expected consistent blank-plus-letter frame dimensions")
        common = math.lcm(*(d for _, d in ratios))
        values = [n*(common//d) for n, d in ratios]
        divisor = math.gcd(*values)
        if not divisor:
            raise ValueError("CTC frame has no positive weight")
        rows.append(tuple(v//divisor for v in values))
    return rows


def _word(word, size):
    if not isinstance(word, str) or any(not 1 <= ord(c)-96 < size for c in word):
        raise ValueError("Spelling outside the CTC alphabet")
    return word


def _restricted(rows, words):
    """Blank/nonblank forward on the complete prefix trie of the nominations."""
    prefixes = {""}
    for word in words:
        if len(word) <= len(rows):
            prefixes.update(word[:n] for n in range(1,len(word)+1))
    order = sorted(prefixes)
    index = {s:i for i,s in enumerate(order)}
    edges = []
    for i, word in enumerate(order[1:], 1):
        p = word[:-1]
        edges.append((i, index[p], ord(word[-1])-96, p.endswith(word[-1])))
    blank, last = [1]+[0]*(len(order)-1), [0]*len(order)
    for frame in rows:
        total = [x+y for x,y in zip(blank, last)]
        # A repeat after ink stays at this word. A repeated new letter must
        # come from a blank-ended parent; a different new letter may use both.
        new_last = [0]*len(order)
        for i, parent, k, repeat in edges:
            new_last[i] = frame[k]*(last[i]+(blank[parent] if repeat else total[parent]))
        blank = [frame[0]*v for v in total]
        last = new_last
    return {s:blank[index[s]]+last[index[s]] if s in index else 0 for s in words}


def _beam(rows, width, keep):
    beam = {"":(1,0)}
    lost = 0
    discarded, frame_totals = [], []
    for t, frame in enumerate(rows):
        expanded = defaultdict(lambda:[0,0])
        for s, (blank,last) in beam.items():
            total = blank+last
            expanded[s][0] += total*frame[0]
            for j, weight in enumerate(frame[1:], 1):
                if not weight:
                    continue
                c = chr(96+j)
                if s.endswith(c):
                    expanded[s][1] += last*weight
                    expanded[s+c][1] += blank*weight
                else:
                    expanded[s+c][1] += total*weight
        masses = {s:b+n for s,(b,n) in expanded.items() if b+n}
        if keep is None:
            retained = sorted(masses, key=lambda s:(-masses[s], s))[:width]
        else:
            retained = [s for s in keep[t] if s in masses]
        beam = {s:expanded[s] for s in retained}
        dropped = sum(masses.values())-sum(masses[s] for s in beam)
        frame_total = sum(frame)
        lost = lost*frame_total+dropped
        discarded.append(dropped)
        frame_totals.append(frame_total)
    # Integer mass of each stratum of first-pruned paths at final depth.
    suffix = 1
    for i in reversed(range(len(rows))):
        discarded[i] *= suffix
        suffix *= frame_totals[i]
    survivors = {s:b+n for s,(b,n) in beam.items()}
    if sum(discarded) != lost or sum(survivors.values())+lost != suffix:
        raise ArithmeticError("Invalid CTC path partition")
    return survivors, discarded, lost


def certify(frame_weights, spellings, classify, *, kept_by_frame=None, beam_width=None):
    """Certify individual spelling and downstream pair MAP under the CTC law.

    classify(word) returns (base, signed_affix) or None, including for "".
    Optionally supply each frame's actual retained prefix strings, or request
    a reference beam (mass descending, then ASCII ascending). Supply neither
    to rescore an external final hypothesis list directly. Distinct terminal
    survivors are always included. The exact numerator strings all share the
    returned integer denominator. Uncertified choices are only lower-mass leaders.
    """
    if isinstance(spellings, str):
        raise ValueError("Supply an iterable of complete spellings")
    rows = _integer_rows(frame_weights)
    size = len(rows[0]) if rows else 27
    nominated = {_word(s,size) for s in spellings}
    beam = None
    if kept_by_frame is not None and beam_width is not None:
        raise ValueError("Choose supplied trace or reference width")
    if beam_width is not None or kept_by_frame is not None:
        if kept_by_frame is None:
            if not isinstance(beam_width, Integral) or beam_width < 1:
                raise ValueError("Beam width must be a positive integer")
            keep = None
        else:
            keep = []
            for layer in kept_by_frame:
                if isinstance(layer, str):
                    raise ValueError("A trace layer must contain complete prefix strings")
                keep.append({_word(s,size) for s in layer})
            if len(keep) != len(rows):
                raise ValueError("Expected exactly one pruning set per frame")
        survivors, first_losses, lost = _beam(rows, beam_width, keep)
        nominated.update(survivors)
        beam = dict(surviving_paths={s:str(n) for s,n in sorted(survivors.items())},
                    first_drop_at_frame=[str(n) for n in first_losses], discarded=str(lost))
    masses = _restricted(rows, sorted(nominated))
    denominator = math.prod(sum(f) for f in rows)
    slack = denominator-sum(masses.values())
    if slack < 0 or beam is not None and (slack > lost or any(masses[s]<n for s,n in survivors.items())):
        raise ArithmeticError("Inconsistent spelling restriction")
    groups = defaultdict(int)
    for word, value in masses.items():
        label = classify(word)
        if label is not None and not (isinstance(label, tuple) and len(label)==2 and
                                      all(isinstance(v,str) for v in label)):
            raise ValueError("Expected a (base,affix) tuple or None")
        groups[label] += value
    # For an individual known spelling its mass is already exact. For a
    # downstream group, every omitted spelling might join a known competitor.
    ranked = sorted(masses, key=lambda s:(-masses[s],s))
    heads = None
    if ranked:
        s = ranked[0]
        rival = max(slack, masses[ranked[1]] if len(ranked)>1 else 0)
        heads = dict(value=s, certified=masses[s]>rival, rival_upper=str(rival))
    ranked_groups = sorted(groups,key=lambda k:(-groups[k],k is None,k or ()))
    pairs = None
    if ranked_groups:
        label = ranked_groups[0]
        rival = slack+(groups[ranked_groups[1]] if len(ranked_groups)>1 else 0)
        pairs = dict(value=label, certified=groups[label]>rival, rival_upper=str(rival))
    return dict(denominator=str(denominator), spelling_numerators={s:str(n) for s,n in masses.items()},
                residual=str(slack), head_choice=heads, pair_choice=pairs, beam=beam,
                groups=[dict(value=k, lower=str(groups[k]),upper=str(groups[k]+slack)) for k in ranked_groups])
