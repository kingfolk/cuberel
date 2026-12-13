#!/bin/zsh
# Question: does bounded upload deferral (8 uploads, per-request waits) lower
# uncached Q1 warm time? parent = #167 (tpch-narrow3), candidate = this branch
# with the temporary XDEPTH=8 knob (tpch-defer-x). Q1 SF1, no input cache,
# profiling Off; 3 processes each, first + 10 warm, P C C P P C (66 samples).
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/uncached-deferral-v2/screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  echo "# $i $v $(uptime)" >> $D/load.txt
  if [ $v = P ]; then $S/tpch-narrow3 metal 1 1 $q > $D/$i-$v.log 2>&1
  else XDEPTH=8 $S/tpch-defer-x metal 1 1 $q > $D/$i-$v.log 2>&1; fi
done
