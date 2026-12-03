"""E71: the conditions under which the two arms ran, and the arms compared by steps. Written after the arms had
started, because the registered condition "nothing else running" was not kept (other work ran beside both arms and
slowed the four-thread training several times over). The registered comparison is at equal seconds of training; with
the seconds of the two arms worth different numbers of steps it no longer compares like with like, so this script
adds what the logs allow: the rate of steps in every interval between evaluations, and the two arms' scores set
against each other at equal numbers of steps (the plain arm's values interpolated on the logarithm of its steps).
It reads the two logs and writes references/evidence/e71_beside_the_mixer_on_cpu/conditions.json; it changes nothing
in result.json.

    python3 scripts/e71_conditions.py
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, EVID = ROOT / "data/e71", ROOT / "references/evidence/e71_beside_the_mixer_on_cpu"
CLEAN = 1.2  # steps a second below which an interval is counted as slowed (the undisturbed rate of either arm is 1.4 to 1.9)


def rates(rows):
    out = []
    for a, b in zip(rows, rows[1:]):
        r = (b["step"] - a["step"]) / (b["trained_seconds"] - a["trained_seconds"])
        out.append(dict(from_seconds=round(a["trained_seconds"]), to_seconds=round(b["trained_seconds"]), steps=b["step"] - a["step"], steps_a_second=round(r, 3), slowed=bool(r < CLEAN)))
    return out


def at_steps(rows, key, step):
    """The value of a score at a number of steps, interpolated on the logarithm of the steps between the two
    evaluations around it; None outside the arm's range."""
    pts = [(r["step"], r["bits_per_character"][key]) for r in rows if r["step"] > 0]
    if step < pts[0][0] or step > pts[-1][0]:
        return None
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s0 <= step <= s1:
            w = 0.0 if s1 == s0 else (math.log(step) - math.log(s0)) / (math.log(s1) - math.log(s0))
            return v0 + w * (v1 - v0)
    return pts[-1][1]


def main():
    beside = [json.loads(l) for l in (W / "mixer/log.jsonl").read_text().splitlines()]
    plain = [json.loads(l) for l in (W / "plain/log.jsonl").read_text().splitlines()]
    res = dict(registered_condition="one arm at a time, nothing else running", kept=False,
               what_ran_beside="single-thread measurements of other tests at the lowest priority (one to five at a time) during the last third of the beside arm and the first half of the plain arm, and for minutes at a time afterwards",
               measured_rates=dict(alone_plain_arm=1.85, with_one_job_beside=0.23, with_five_beside=0.1, note="steps a second of the plain arm in ten-minute intervals; SCHED_IDLE for the job beside made no difference"),
               beside=dict(steps=beside[-1]["step"], trained_seconds=beside[-1]["trained_seconds"], intervals=rates(beside)),
               plain=dict(steps=plain[-1]["step"], trained_seconds=plain[-1]["trained_seconds"], intervals=rates(plain)))
    for arm in ("beside", "plain"):
        iv = res[arm]["intervals"]
        res[arm]["seconds_slowed"] = int(sum(i["to_seconds"] - i["from_seconds"] for i in iv if i["slowed"]))
    rows = []
    for r in beside[1:]:
        p_join, p_net = at_steps(plain, "joined_with_other_memory", r["step"]), at_steps(plain, "network_second_half", r["step"])
        rows.append(dict(steps=r["step"], beside_joined=r["bits_per_character"]["joined"], plain_joined_with_the_mixer=p_join, beside_minus_plain_joined=None if p_join is None else r["bits_per_character"]["joined"] - p_join,
                         beside_network_alone=r["bits_per_character"]["network_second_half"], plain_network_alone=p_net))
    res["at_equal_steps"] = rows
    common = [r for r in rows if r["beside_minus_plain_joined"] is not None]
    res["at_equal_steps_summary"] = dict(evaluations_of_the_beside_arm_in_the_plain_arms_range=len(common),
                                         beside_join_below_plain_join_at=int(sum(r["beside_minus_plain_joined"] < 0 for r in common)),
                                         at_the_last_common=common[-1] if common else None,
                                         caution="the step size follows the seconds of training, not the steps, so at equal steps the two arms stood at different points of the schedule; a slowed interval early (plain arm) and late (beside arm) are not the same loss")
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "conditions.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(beside=dict(steps=res["beside"]["steps"], slowed=res["beside"]["seconds_slowed"]), plain=dict(steps=res["plain"]["steps"], slowed=res["plain"]["seconds_slowed"]), summary=res["at_equal_steps_summary"]), indent=1))
    for r in rows:
        print(r["steps"], round(r["beside_joined"], 3), None if r["plain_joined_with_the_mixer"] is None else round(r["plain_joined_with_the_mixer"], 3), "| network alone", round(r["beside_network_alone"], 3), None if r["plain_network_alone"] is None else round(r["plain_network_alone"], 3))


if __name__ == "__main__":
    main()
