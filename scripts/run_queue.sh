#!/usr/bin/env bash
# Restart-safe experiment queue. Every stage is skipped when its frozen result
# exists, so running this script again after a machine restart continues where
# the queue stopped. Two lanes run side by side; the wall-clock-budgeted E3b
# run starts only when both lanes are finished, so it has the CPU to itself.
#   bash scripts/run_queue.sh            # start (or continue) the whole queue
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LOG=data/queue.log
mkdir -p data/zh_glyph data/ptlm data/cuneiform

note() { echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; }

# the queue is held while data/queue.hold exists (the machine is wanted for something else); remove the file and run this script again
if [ -e data/queue.hold ]; then note "held (data/queue.hold)"; exit 0; fi

# stage <result file> <log file> <command...>
stage() {
  local result="$1" log="$2"; shift 2
  # a copy of this command that is already running (started before a restart of
  # this script) is waited for, never duplicated
  local pattern; pattern="$(echo "$*" | sed 's/^python3 -W ignore //')"
  while pgrep -f -- "${pattern}\$" > /dev/null; do sleep 30; done
  if [ -e "$result" ]; then note "skip  $result"; return 0; fi
  note "start $result"
  if "$@" > "$log" 2>&1; then note "done  $result"; else note "FAIL  $result (see $log)"; fi
}

wait_legacy() {  # chains started before this script existed
  while pgrep -f "$1" > /dev/null; do sleep 30; done
}

lane_a() {  # Chinese and cuneiform
  wait_legacy "data/zh_glyph/run_rest.sh"
  stage references/evidence/e4_zh/GT.json data/zh_glyph/train_GT.log python3 -W ignore scripts/train_zh_glyph.py GT
  stage references/evidence/e4_zh/E.json data/zh_glyph/train_E.log python3 -W ignore scripts/train_zh_glyph.py E
  stage references/evidence/e15_zh/KT.json data/zh_glyph/train_KT.log python3 -W ignore scripts/train_zh_hybrid.py KT
  stage references/evidence/e15_zh/KG.json data/zh_glyph/train_KG.log python3 -W ignore scripts/train_zh_hybrid.py KG
  stage references/evidence/e12_zh/multiform.json data/zh_glyph/train_GM.log python3 -W ignore scripts/train_zh_multiform.py
  stage references/evidence/e12_zh/chunk.json data/zh_glyph/train_C2.log python3 -W ignore scripts/train_zh_chunk.py
  stage references/evidence/e12_zh/chunk4.json data/zh_glyph/train_C4.log python3 -W ignore scripts/train_zh_chunk4.py
  stage references/evidence/e13_cuneiform/T.json data/cuneiform/train_T.log python3 -W ignore scripts/train_cuneiform.py T
  stage references/evidence/e13_cuneiform/G.json data/cuneiform/train_G.log python3 -W ignore scripts/train_cuneiform.py G
  note "lane A finished"; touch data/queue_lane_a.done
}

ptlm_arm() {  # <version>
  local v="$1"
  stage models/ptlm_$v/aware/fit.json data/ptlm/train_aware_$v.log python3 -W ignore scripts/train_ptlm.py aware $v
  stage models/ptlm_$v/blind/fit.json data/ptlm/train_blind_$v.log python3 -W ignore scripts/train_ptlm.py blind $v
  stage references/evidence/ptlm_$v/results.json data/ptlm/evaluate_$v.log python3 -W ignore scripts/evaluate_ptlm.py $v
}

lane_b() {  # English PTLM arms and the long Chinese transformer
  wait_legacy "data/ptlm/run_v4.sh"
  ptlm_arm v4
  stage references/evidence/ptlm_v4/gate_auc.json data/ptlm/gate_auc.log python3 -W ignore scripts/gate_auc.py v3 v4
  stage references/evidence/e11b_zh/T_long.json data/zh_glyph/train_T_long.log python3 -W ignore scripts/train_zh_long.py
  ptlm_arm v3m
  stage references/evidence/ptlm_v3x/data.json data/ptlm/prepare_x.log python3 -W ignore scripts/prepare_ptlm_x.py
  ptlm_arm v3x
  note "lane B finished"; touch data/queue_lane_b.done
}

rm -f data/queue_lane_a.done data/queue_lane_b.done
note "queue started"
lane_a &
lane_b &
wait
stage references/evidence/ptlm_efficiency/transformer_14336s.json data/ptlm/token_lm_14336.log python3 -W ignore scripts/train_token_lm.py 14336
note "queue finished"
