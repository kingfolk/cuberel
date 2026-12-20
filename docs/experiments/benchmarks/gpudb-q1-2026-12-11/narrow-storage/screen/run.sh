#!/bin/zsh
# Question: does U8/U16 input storage lower Q1 warm time?
# parent = #166 (71ecee3, tpch-p166), candidate = narrow storage, branch-free encoder (tpch-narrow2)
# Q1 SF1, input cache 512 MiB, profiling Off; 3 processes each, first + 10 warm.
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=/Users/devilhill/Codes/cuberel/docs/benchmarks/gpudb-q1-2026-12-11/narrow-storage/screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-p166; else b=$S/tpch-narrow2; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  TPCH_INPUT_CACHE_MIB=512 $b metal 1 1 $q > $D/$i-$v.log 2>&1
done
