#!/bin/zsh
# Question: does U8/U16 storage speed up Q1 without an input cache (gather + upload)?
# parent = 71ecee3 (tpch-p166), candidate = tpch-narrow2; profiling Off, no input cache.
# 2 processes each, first + 5 warm, order P C C P (24 samples).
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/narrow-storage/uncached
q=1,1,1,1,1,1
i=0
for v in P C C P; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-p166; else b=$S/tpch-narrow2; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  $b metal 1 1 $q > $D/$i-$v.log 2>&1
done
