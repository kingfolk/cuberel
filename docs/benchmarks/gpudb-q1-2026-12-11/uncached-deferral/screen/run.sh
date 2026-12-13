#!/bin/zsh
# No input cache. parent = #165/#166 code (tpch-cand6), candidate = deferred uploads + parallel gather (tpch-cand11)
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/uncached-deferral/screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-cand6; else b=$S/tpch-cand11; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  $b metal 1 1 $q > $D/$i-$v.log 2>&1
done
