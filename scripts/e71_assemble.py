"""E71 (references/beside_the_mixer_on_cpu_protocol.md): assemble the two arms' logs into
references/evidence/e71_beside_the_mixer_on_cpu/result.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, EVID = ROOT / "data/e71", ROOT / "references/evidence/e71_beside_the_mixer_on_cpu"


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    beside = [json.loads(l) for l in (W / "mixer/log.jsonl").read_text().splitlines()]
    plain = [json.loads(l) for l in (W / "plain/log.jsonl").read_text().splitlines()]
    mixer_seconds = beside[0]["memory_seconds"]
    B, P = beside[-1]["bits_per_character"], plain[-1]["bits_per_character"]
    # at every evaluation from the second on: the beside arm's join against the plain network joined with the mixer at the same seconds (mixer seconds counted)
    def plain_at(sec):
        before = [r for r in plain if r["trained_seconds"] <= sec]
        return before[-1]["bits_per_character"]["joined_with_other_memory"] if before else None
    pairs = [dict(seconds=r["trained_seconds"] + mixer_seconds, beside_joined=r["bits_per_character"]["joined"], plain_joined=plain_at(r["trained_seconds"] + mixer_seconds)) for r in beside[1:]]
    res = dict(protocol="references/beside_the_mixer_on_cpu_protocol.md", mixer_seconds=mixer_seconds, beside=beside, plain=plain,
               end=dict(beside_joined=B["joined"], beside_network_alone=B["network_second_half"], mixer_alone=B["memory"], plain_network_alone=P["network_second_half"], plain_joined_with_the_mixer=P["joined_with_other_memory"]),
               pairs=pairs)
    E = res["end"]
    res["predictions"] = dict(a_better_partner=bool(E["beside_joined"] <= E["plain_joined_with_the_mixer"] - 0.02),
                              ahead_throughout=bool(all(p["plain_joined"] is not None and p["beside_joined"] < p["plain_joined"] for p in pairs)),
                              the_division_of_labour_shows=bool(E["beside_network_alone"] > E["plain_network_alone"]),
                              the_join_beats_either_part=bool(E["beside_joined"] < E["mixer_alone"]))
    p = res["predictions"]
    res["decisions"] = dict(training_beside_makes_the_better_partner_at_this_size=bool(p["a_better_partner"] and p["ahead_throughout"]))
    EVID.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(end=E, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    main()
