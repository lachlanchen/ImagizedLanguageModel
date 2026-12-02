"""Write the E66 curve directly from the terminal, matched-position logs."""
import json


def write_e66(evidence, figures, number):
    replay_path=evidence/"e66_frozen_join.json"
    decision_path=evidence/"e66_registered_decision.json"
    if not replay_path.exists() or not decision_path.exists():
        return
    report=json.loads(replay_path.read_text())
    decision=json.loads(decision_path.read_text())
    if not report["replay_valid"]:
        raise ValueError("Frozen endpoint comparison failed its replay tolerance")
    times={}
    curves={}
    for arm in ("plain","mixer"):
        path=evidence/"e66_training_beside_the_mixer"/(arm+".jsonl")
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        times[arm]=[(r["trained_seconds"]+r["memory_seconds"])/60 for r in rows]
        key="joined" if arm=="mixer" else "network_second_half"
        curves[arm]=[r["bits_per_character"][key] for r in rows]
        number("GPU"+("Plain" if arm=="plain" else "Joined"),curves[arm][-1])
    number("GPUPrep",report["common_memory_seconds"]/60,"{:.1f}")
    number("GPUPostJoin",report["arms"]["plain"]["joined"])
    number("GPUTrainDelta",report["gain_joint_training_bpc"])
    pred=decision["predictions"]
    number("GPUOutcomes",", ".join(k+" "+v["status"] for k,v in pred.items()))
    lines=[r"""\begin{tikzpicture}
\begin{axis}[width=.77\linewidth,height=57mm,xmin=0,xmax=170,ymin=1.4,ymax=4.6,
xlabel={Training and preparation (minutes)},ylabel={Registered bits per character},
legend style={at={(0.98,0.98)},anchor=north east,draw=none,font=\sffamily\scriptsize},
tick label style={font=\sffamily\scriptsize},label style={font=\sffamily\small}]"""]
    for arm,color,title in (("plain","ilmblue","Network alone"),("mixer","ilmorange","Jointly trained network and memory")):
        coords=" ".join(f"({x:.5f},{y:.6f})" for x,y in zip(times[arm],curves[arm],strict=True))
        lines.extend([rf"\addplot[{color},thick,mark=*,mark size=1pt] coordinates {{{coords}}};",rf"\addlegendentry{{{title}}}"])
    wall=times["plain"][-1]+report["common_memory_seconds"]/60
    lines.extend([rf"\addplot[only marks,ilmgreen,mark=x,mark size=4pt,very thick] coordinates {{({wall:.5f},{report['arms']['plain']['joined']:.6f})}};",
                  r"\addlegendentry{Plain endpoint given the same memory}",r"\end{axis}",r"\end{tikzpicture}"])
    (figures/"fig_e66_workstation.tex").write_text("\n".join(lines)+"\n")
