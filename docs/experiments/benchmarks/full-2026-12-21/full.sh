#!/bin/zsh
# Full benchmark, 2026-12-21: resident TPC-H / SSB / ClickBench with metal and host
# (no device), then the TPC-H SF10 changed-constant comparison.
set -u
B=~/Library/Caches/cuberel-bench
R=/Users/devilhill/Codes/cuberel
OUT=$B/runs/2026-12-21-full
PY=$B/venv/bin/python
mkdir -p $OUT
cd $R
log() { echo "$*" >> $OUT/log.txt }
waitquiet() {
  local n=0
  while (( $(sysctl -n vm.loadavg | awk '{print int($2)}') >= 3 && n < 40 )); do sleep 30; (( n++ )); done
  log "load before: $(uptime) (waited $((n * 30)) s)"
}
run() {
  local name=$1; shift
  [[ -s $OUT/$name.txt ]] && { log "skip $name"; return }
  waitquiet
  log "== $name $(date)"
  $B/locked.sh $PY scripts/bench_parquet.py "$@" --json $OUT/$name.jsonl > $OUT/$name.txt 2>> $OUT/log.txt \
    || log "FAILED $name"
  log "-- $name done $(date)"
}
for sf in 10 1; do
  run tpch-sf$sf-metal tpch $B/parquet/sf$sf --resident --runs 5 --engines duckdb,cuberel
  run tpch-sf$sf-host tpch $B/parquet/sf$sf --resident --runs 5 --engines cuberel --device host
  run ssb-sf$sf-metal ssb $B/parquet/ssb$sf --resident --runs 5 --engines duckdb,cuberel
  run ssb-sf$sf-host ssb $B/parquet/ssb$sf --resident --runs 5 --engines cuberel --device host
done
run cb-metal clickbench $B/parquet/hits --resident --runs 5 --engines duckdb,cuberel
run cb-host clickbench $B/parquet/hits --resident --runs 5 --engines cuberel --device host
log "resident done $(date)"
if [[ ! -e $OUT/tpch-cmp-sf10/summary.done ]]; then
  waitquiet
  log "== tpch-cmp-sf10 $(date)"
  $B/locked.sh $PY benchmarks/compare/bench.py run $OUT/tpch-cmp-sf10 --sf 10 --rounds 3 \
    --engines cuberel,duckdb >> $OUT/tpch-cmp-sf10.log 2>&1 || log "FAILED tpch-cmp-sf10"
  rm -f $OUT/tpch-cmp-sf10/tpch
  touch $OUT/tpch-cmp-sf10/summary.done
fi
log "all done $(date)"
