#!/bin/bash
# Relaunch everything that a machine restart killed: the queue and every standalone
# test that has no frozen result yet. Safe to run at any time; a test that is already
# running is left alone. Each test resumes from its own files.
cd "$(dirname "$0")/.."
start() {  # name, result file, command; a test counts as running while its script is
  [ -f "$2" ] && return
  pgrep -f "scripts/$1_" > /dev/null && return
  mkdir -p "data/$1"
  (setsid nohup bash -c "$3 >> data/$1/run.log 2>&1; echo \"exit \$?\" >> data/$1/run.log" > /dev/null 2>&1 < /dev/null &)
  echo "started $1"
}
pgrep -f "scripts/run_queue.sh" > /dev/null || { (setsid nohup bash scripts/run_queue.sh > /dev/null 2>&1 < /dev/null &); echo "started queue"; }
start e33 references/evidence/e33_one_layer/result.json "python3 -W ignore scripts/e33_one_layer.py"
start e34 references/evidence/e34_page_image/result.json "python3 -W ignore scripts/e34_page_image.py"
# E35 (training on 41 font families) was withdrawn on 30 November 2026 before any scoring: see references/font_coverage_protocol.md
start e39 references/evidence/e39_reading_eye/result.json "python3 -W ignore scripts/e39_reading_eye.py"
start e40 references/evidence/e40_eye_pose/result.json "python3 -W ignore scripts/e40_eye_pose.py"
# E41 runs last: its rule is known to be wrong (see references/eye_consistency_protocol.md) and it only documents that
pgrep -f "scripts/e4[2345]_" > /dev/null || { [ -f references/evidence/e40_eye_pose/result.json ] && start e41 references/evidence/e41_eye_adaptation/result.json "python3 -W ignore scripts/e41_eye_adaptation.py"; }
# E36 runs in two processes (counts, then the suffix array) and waits by itself for free memory
[ -f references/evidence/e40_eye_pose/result.json ] && start e42 references/evidence/e42_eye_consistency/result.json "python3 -W ignore scripts/e42_eye_consistency.py"
start e43 references/evidence/e43_eye_selfcheck/result.json "python3 -W ignore scripts/e43_eye_selfcheck.py"
start e44 references/evidence/e44_eye_selfcheck2/result.json "python3 -W ignore scripts/e44_eye_selfcheck2.py"
start e45 references/evidence/e45_eye_page_rate/result.json "python3 -W ignore scripts/e45_eye_page_rate.py"
# E36 needs 9.5 GB to itself; it is held back while the eye tests (E40, E41) are running
pgrep -f "scripts/e4[012345]_" > /dev/null || start e36 references/evidence/e36_suffix_memory_2p27/result.json "bash -c 'for i in 1 2; do python3 -W ignore scripts/e36_suffix_memory_2p27.py; done'"
