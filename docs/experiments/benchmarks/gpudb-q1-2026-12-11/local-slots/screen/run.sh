#!/bin/zsh
# parent = #162 (3790310, tpch-cand2), candidate = local slot rule (tpch-cand4)
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/local-slots/screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-cand2; else b=$S/tpch-cand4; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  TPCH_INPUT_CACHE_MIB=512 $b metal 1 1 $q > $D/$i-$v.log 2>&1
done
