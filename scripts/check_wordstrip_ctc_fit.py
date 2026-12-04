"""Recount the two registered FIT head crops with an independent CTC state chain."""
from collections import defaultdict
from hashlib import sha256
from fractions import Fraction
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from ilm import ctc_mass_certificate as certificate
from ilm import printed_derivative as motor
from ilm.visual_lm import word_strip


CROPS = Path("references/evidence/pictured_head_analysis")
PINS = {"prefix":"4c46ecd629c1504aa476099e9b22e29c9eefc2c86aebb656b44340cd2113d194",
        "suffix":"00778894572049ad98cb0bd55adace290cc2588c1999ee4e538092b258336b18"}


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def integer_frames(matrix):
    # Each float is exactly dyadic. Keep the largest power-of-two denominator
    # per row without removing common factors. The certificate may reduce them.
    rows = []
    for row in matrix:
        exact = [Fraction.from_float(float(x)) for x in row]
        scale = max(q.denominator for q in exact)
        rows.append([q.numerator*(scale//q.denominator) for q in exact])
    return rows


def forward(rows, spelling):
    # States alternate blank and successive target letters. Only a nonblank
    # unequal to the letter two states back permits the skip transition.
    classes = [0]
    for c in spelling:
        classes.extend((ord(c)-96,0))
    state = [1]+[0]*(len(classes)-1)
    for row in rows:
        updated = []
        for j,c in enumerate(classes):
            mass = state[j]
            if j:
                mass += state[j-1]
            if j>=2 and c and c!=classes[j-2]:
                mass += state[j-2]
            updated.append(mass*row[c])
        state = updated
    return sum(state[-2:])


def run():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Pin the FIT replay to one core")
    torch.set_num_threads(1)
    reader = motor.Reader.load()
    result = {}
    for name, pin in PINS.items():
        raw = (CROPS/(name+"_head.png")).read_bytes()
        assert sha256(raw).hexdigest() == pin
        matrix, greedy = reader.frames(raw)
        start = perf_counter()
        arms, cert = reader.decisions(matrix,greedy)
        decision_seconds = perf_counter()-start
        nominees = sorted(set([greedy,*motor.prefix_beam(matrix,16)]))
        assert nominees == sorted(cert["spelling_numerators"])
        start = perf_counter()
        rows = integer_frames(matrix)
        total = math.prod(sum(row) for row in rows)
        counts = {s:forward(rows,s) for s in nominees}
        rest = total-sum(counts.values())
        verified = {s:int(v) for s,v in cert["spelling_numerators"].items()}
        denominator = int(cert["denominator"])
        assert all(n*denominator == verified[s]*total for s,n in counts.items())
        assert int(cert["residual"])*total == rest*denominator
        groups = defaultdict(int)
        for s,n in counts.items():
            analysis = reader.parse(s,"joint")
            label = (analysis["base"],analysis["affix"]) if analysis["status"]=="ok" else None
            groups[label] += n
        for record in cert["groups"]:
            tag = record["value"]
            assert int(record["lower"])*total == groups[tag]*denominator
            assert int(record["upper"])*total == (groups[tag]+rest)*denominator
        spelling = min(counts,key=lambda s:(-counts[s],s))
        label = min(groups,key=lambda k:(-groups[k],k is None,k or ()))
        head_competition = max([rest]+[n for s,n in counts.items() if s!=spelling])
        pair_competition = rest+max([0]+[n for k,n in groups.items() if k!=label])
        assert cert["head_choice"]["value"]==spelling and cert["pair_choice"]["value"]==label
        assert int(cert["head_choice"]["rival_upper"])*total==head_competition*denominator
        assert int(cert["pair_choice"]["rival_upper"])*total==pair_competition*denominator
        assert cert["head_choice"]["certified"]==(counts[spelling]>head_competition)
        assert cert["pair_choice"]["certified"]==(groups[label]>pair_competition)
        assert arms["beam"]["head"]==spelling
        actual = arms["pooled"]
        assert (None if actual["status"]=="abstain" else (actual["base"],actual["affix"]))==label
        recount_seconds = perf_counter()-start
        majority = 2*counts[greedy] > total
        start = perf_counter()
        for mode in ("beam","pooled"):
            fast, used = reader.select(matrix,greedy,mode,early=True)
            assert used == majority and fast == arms[mode]
            if majority:
                assert fast == reader.parse(greedy,"joint")
        fast_seconds = perf_counter()-start
        # Also exercise propagated pruning at native dimensions. This reference
        # beam uses exact comparisons; the production beam chooses with floats.
        ref = certificate.certify(matrix,nominees,lambda s:None,beam_width=16)
        eq_final_sets = set(ref["beam"]["surviving_paths"]) == set(motor.prefix_beam(matrix,16))
        lost = int(ref["beam"]["discarded"])
        ref_total = int(ref["denominator"])
        result[name] = dict(source_png_sha256=pin,frame_weights_sha256=sha256(matrix.astype("<f8").tobytes()).hexdigest(),
                            shape=list(matrix.shape), nominees=len(nominees),groups=len(groups),
                            greedy_equals_rescored_winner=greedy==spelling,
                            spelling_mass=counts[spelling]/total, residual=rest/total,
                            pair_lower=groups[label]/total,pair_upper=(groups[label]+rest)/total,
                            majority_shortcut=majority, complete_fast_records_matched=2,
                            two_fast_decisions_and_check_seconds=fast_seconds,
                            head_certified=counts[spelling]>head_competition,
                            pair_certified=groups[label]>pair_competition,
                            reference_beam_first_drop_mass=lost/ref_total,
                            reference_terminal_sets_equal=eq_final_sets,denominator_digits=len(str(denominator)),
                            full_decision_seconds=decision_seconds, independent_recount_seconds=recount_seconds)
    return dict(crops="Two fixed primary 24px FIT head rows, normalized by the frozen optical front end",
                sha256={str(p):file_hash(p) for p in [Path(__file__).resolve().relative_to(motor.ROOT),
                       Path(certificate.__file__).relative_to(motor.ROOT),Path(motor.__file__).relative_to(motor.ROOT),
                       Path(word_strip.__file__).relative_to(motor.ROOT),motor.OPTICS.relative_to(motor.ROOT),
                       (motor.MORPH/"fit.json").relative_to(motor.ROOT)]}, sources=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(),indent=2)+"\n")
