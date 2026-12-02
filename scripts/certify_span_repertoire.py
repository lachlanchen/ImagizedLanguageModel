"""Check the observed finite writing ceiling with Lean from both frozen per-image judgments."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence/reviewed_span_choice"
FORMAL = ROOT / "formal/span_list"
LEAN = ROOT / "artifacts/role_binding_v1/tools/lean-4.12.0-linux/bin/lean"


def sh(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    read = lambda n: json.loads((EVIDENCE / n).read_bytes())
    frozen = read("repertoire_frozen.json")
    roster = read("repertoire_map.json")
    result = read("repertoire_result.json")
    if result["frozen"] != sh(EVIDENCE / "repertoire_frozen.json"):
        raise ValueError("Verdict binding changed")
    assess = []
    for n, h in frozen.items():
        if sh(EVIDENCE / n) != h:
            raise ValueError("Changed assessor")
        assess.append({r["id"]: r["grammar"] and r["meaning"] for r in read(n)})
    rows = []
    for r in roster:
        flags = [str(all(a[c["id"]] for a in assess)).lower() for c in r["choices"]]
        selected = flags[r["chosen"]]
        rows.append(f"  ⟨{selected}, [{', '.join(flags)}], by decide⟩")
    T = result["totals"]
    content = (
        """import EvidenceWriterCeiling

/- The family order and acceptance predicates are reproduced from the two
   frozen per-image reviews by scripts/certify_span_repertoire.py. -/
namespace ReviewedSpanRepertoire
open EvidenceWriterCeiling

def pages : List Observation := [
"""
        + ",\n".join(rows)
        + f"""
]

theorem observed : errors pages = {12-T['reviewed']} ∧ unreachable pages = {T['repertoire_loss']}
    ∧ missed pages = {T['selection_loss']} := by decide

theorem observed_partition : errors pages = unreachable pages + missed pages :=
  decompose pages

private theorem unavailableCount (xs : List Observation) :
    unreachable xs = ((xs.map (fun o => o.alternatives)).filter (fun v => !v.any id)).length := by
  induction xs with
  | nil => rfl
  | cons o tail ih =>
    cases h : o.alternatives.any id <;> simp [unreachable, reachable, h] at ih ⊢ <;> omega

/-- Any writer selecting from these same alternatives loses at least as many
pages as have no accepted production, even if its selection is perfect. -/
theorem any_selector (other : List Observation)
    (same : other.map (fun o => o.alternatives) = pages.map (fun o => o.alternatives)) :
    {T['repertoire_loss']} ≤ errors other := by
  have h : unreachable other = unreachable pages := by
    rw [unavailableCount other, unavailableCount pages, same]
  have k := decompose other
  have n := observed.2.1
  omega

#print axioms observed
#print axioms observed_partition
#print axioms any_selector
end ReviewedSpanRepertoire
"""
    )
    path = FORMAL / "ReviewedSpanRepertoire.lean"
    receipt = EVIDENCE / "formal_ceiling.json"
    if path.exists() and path.read_text() != content:
        raise ValueError("Previous certificate disagrees")
    with TemporaryDirectory() as td:
        stage = Path(td)
        (stage / path.name).write_text(content)
        env = {**os.environ, "LEAN_PATH": td}
        subprocess.run(
            [
                str(LEAN),
                "-o",
                str(stage / "EvidenceWriterCeiling.olean"),
                "EvidenceWriterCeiling.lean",
            ],
            cwd=FORMAL,
            check=True,
            env=env,
        )
        solved = subprocess.run(
            [str(LEAN), path.name], cwd=stage, env=env, capture_output=True, text=True
        )
        if solved.returncode:
            raise RuntimeError(solved.stdout + solved.stderr)
        stdout = solved.stdout
        if "sorryAx" in stdout or "warning:" in stdout:
            raise ValueError(stdout)
    path.write_text(content)
    audit = dict(
        version=subprocess.check_output([str(LEAN), "--version"], text=True).strip(),
        source=sh(path),
        theorem=sh(FORMAL / "EvidenceWriterCeiling.lean"),
        raw_reviews=frozen,
        panel=sh(EVIDENCE / "repertoire_map.json"),
        result=sh(EVIDENCE / "repertoire_result.json"),
        kernel_stdout=stdout,
    )
    if receipt.exists() and json.loads(receipt.read_bytes()) != audit:
        raise ValueError("Conflicting previous audit")
    receipt.write_text(json.dumps(audit, indent=2) + "\n")
    print(stdout)


if __name__ == "__main__":
    main()
