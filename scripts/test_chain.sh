#!/bin/bash
# name, result file, script
run() {
  [ -f "$2" ] && return
  mkdir -p "data/$1"
  python3 -W ignore "$3" >> "data/$1/run.log" 2>&1; echo "exit $?" >> "data/$1/run.log"
}
run e45 references/evidence/e45_eye_page_rate/result.json scripts/e45_eye_page_rate.py
run e44 references/evidence/e44_eye_selfcheck2/result.json scripts/e44_eye_selfcheck2.py
run e43 references/evidence/e43_eye_selfcheck/result.json scripts/e43_eye_selfcheck.py
# E41's pooling rule is known to be wrong (references/eye_consistency_protocol.md); it runs to document that
run e41 references/evidence/e41_eye_adaptation/result.json scripts/e41_eye_adaptation.py
# E36 runs in two processes (counts, then the suffix array) and needs 9.5 GB to itself
run e36 references/evidence/e36_suffix_memory_2p27/result.json scripts/e36_suffix_memory_2p27.py
run e36 references/evidence/e36_suffix_memory_2p27/result.json scripts/e36_suffix_memory_2p27.py
