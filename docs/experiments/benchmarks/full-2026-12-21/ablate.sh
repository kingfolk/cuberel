#!/bin/zsh
# GPU ablations, 2026-12-21.
# 1) tpch.rs path: same binary, default vs --cpu-placement, queries with device memory.
# 2) parquet/database path: metal vs host, interleaved per query and round.
set -u
B=~/Library/Caches/cuberel-bench
R=/Users/devilhill/Codes/cuberel
OUT=$B/runs/2026-12-21-full/ablate
PY=$B/venv/bin/python
BIN=$R/target/release/examples/parquet_queries
mkdir -p $OUT
cd $R
waitquiet() {
  local n=0
  while (( $(sysctl -n vm.loadavg | awk '{print int($2)}') >= 3 && n < 20 )); do sleep 30; (( n++ )); done
}
for q in 1 6 13 15; do
  waitquiet
  for v in default cpu; do
    flags=(); [[ $v == cpu ]] && flags=(--cuberel-flags=--cpu-placement)
    $B/locked.sh $PY benchmarks/compare/bench.py run $OUT/tpch-$v --sf 10 --rounds 3 \
      --engines cuberel --queries $q $( [[ -e $OUT/tpch-$v/raw.jsonl ]] && echo --resume ) $flags \
      >> $OUT/tpch.log 2>&1 || echo "FAILED $v q$q" >> $OUT/tpch.log
    rm -f $OUT/tpch-$v/tpch
  done
done
for q in 1 6 7 9 15 21; do
  waitquiet
  for r in 1 2 3; do
    order=(metal host); (( r % 2 == 0 )) && order=(host metal)
    for d in $order; do
      $B/locked.sh $BIN $d $B/parquet/sf10 benchmarks/tpch/create.sql benchmarks/tpch \
        --runs 8 --partitions 8 --only $q --memory --engine cuberel 2>>$OUT/pq.err \
        | grep '^{' | sed "s/^{/{\"mode\":\"$d\",\"round\":$r,/" >> $OUT/pq.jsonl
    done
  done
done
echo done >> $OUT/pq.err
