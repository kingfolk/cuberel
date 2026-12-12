#!/bin/zsh
S=/private/tmp/claude-502/s/464789314450/scratchpad
D=$S/opt/defer-screen
q=1,1,1,1,1,1,1,1,1,1,1
i=0
for v in P C C P P C; do
  i=$((i+1))
  if [ $v = P ]; then b=$S/tpch-parent; else b=$S/tpch-cand; fi
  echo "# $i $v $(uptime)" >> $D/load.txt
  TPCH_INPUT_CACHE_MIB=512 $b metal 1 1 $q > $D/$i-$v.log 2>&1
done
