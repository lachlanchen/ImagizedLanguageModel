import IlmTheory.PhraseCapacity

open IlmTheory.PhraseCapacity

/- tla:earlier_egyptian:9 in the first 32 FIT rows. The target and both complete
   pre-beam edge tables use the writer's ordered German slot IDs. -/
private def contextRows : List (List (Edge Nat)) := [
  [],
  [(0, [251]), (0, [465]), (0, []), (0, [281]), (0, [1287]), (0, [630]), (0, [1361]), (0, [1])],
  [(1, [54]), (1, [55]), (1, [58])],
  [(2, [56]), (2, []), (2, [160]), (2, [298]), (2, [209]), (2, [132]), (2, [40]), (2, [56, 132]), (0, [54, 55, 56, 57, 58])],
  [(3, []), (3, [35]), (3, [40]), (3, [81]), (3, [20]), (3, [27]), (3, [1481]), (3, [31])],
  [(4, [53])],
  [(5, []), (5, [993]), (5, [28]), (5, [203]), (5, [3049]), (5, [12425]), (5, [52]), (5, [242]), (3, [52, 35, 28, 53, 30])]]

private def contextGraph : Graph Nat := fun i => (contextRows[i]?).getD []

private def inkRows : List (List (Edge Nat)) := [
  [],
  [(0, [251]), (0, []), (0, [465]), (0, [281]), (0, [1287]), (0, [630]), (0, [1361]), (0, [1])],
  [(1, [55]), (1, [58]), (1, [661]), (1, [661, 662, 663]), (1, [662]), (1, [663])],
  [(2, [56]), (2, []), (2, [483]), (2, [16]), (2, [154]), (2, [298]), (2, [1783]), (2, [154, 16]), (0, [55, 56, 57, 58])],
  [(3, []), (3, [35]), (3, [20]), (3, [40]), (3, [81]), (3, [1481]), (3, [27]), (3, [1102])],
  [(4, [53]), (4, [54])],
  [(5, [12425]), (5, [269]), (5, []), (5, [88]), (5, [993]), (5, [3398]), (5, [28]), (5, [203]), (3, [52, 35, 28, 53, 30, 54])]]

private def inkGraph : Graph Nat := fun i => (inkRows[i]?).getD []

private def target : List Nat := [52, 35, 28, 53, 30, 54, 55, 56, 57, 58]

set_option maxRecDepth 10000
set_option maxHeartbeats 1000000

example : accepts contextGraph Prod.snd 6 target = true := by decide
example : accepts inkGraph Prod.snd 6 target = true := by decide
example : accepts (shared contextGraph inkGraph) Prod.snd 6 target = false := by decide
