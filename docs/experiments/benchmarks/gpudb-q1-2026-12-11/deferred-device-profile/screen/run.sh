#!/bin/zsh
# Device mode: parent = #164 (ca2cd8b, tpch-cand4), candidate = deferred windows (tpch-cand6)
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/deferred-device-profile/screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-cand4; else b=$S/tpch-cand6; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  TPCH_INPUT_CACHE_MIB=512 $b metal 1 1 $q --profiling-device > $D/$i-$v.log 2>&1
done
