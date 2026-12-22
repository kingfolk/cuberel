# 默认连接中共享重复子计划

在 Apple M1、16 GiB、8 线程上，使用同一份 `tpch_connect` 二进制和相同的内存限制，仅改变共享开关。每一对以不同顺序相邻执行，三轮各一个新进程。每进程执行原题、变体 1、变体 2 各两次。首次为第一次，换常量首次为两个变体各自首次的均值，累计为六次查询之和。下表为各指标的进程中位数，单位 ms。左列数值关闭共享，右列使用新的默认值。

| SF10 | 连接 | 首次 | 换常量首次 | 六次累计 |
|---|---|---:|---:|---:|
| Q11 | CPU | 26.5 → 20.5 | 25.9 → 18.2 | 158.5 → 113.9 |
| Q11 | 自动 | 25.4 → 20.4 | 24.4 → 18.4 | 150.6 → 113.8 |
| Q15 | CPU | 271.0 → 206.0 | 130.4 → 74.3 | 921.1 → 588.6 |
| Q15 | 自动 | 1188.7 → 944.9 | 62.2 → 41.1 | 1499.0 → 1150.9 |

[关闭共享](benchmarks/placement-p1-2026-12-22/sharing/disabled/raw.jsonl)和[默认共享](benchmarks/placement-p1-2026-12-22/sharing/default/raw.jsonl)共 24 个进程，144 次执行均通过 DuckDB 参考校验。没有查询池重试、查询池驱逐、设备流失败或预约拒绝。Q11 未向设备提交请求。Q15 的 Metal 输入缓存为 1 GiB，每进程都是 233 次未命中，命中数从 2563 降到 1165，处理的输入批次从 2796 减到 1398，设备请求从 2808 减到 1404。每轮都出现相同变化。计时后的三份解释计划各有两个共享读者，关闭时为零。

默认连接的每组共享预算为 64 MiB 和总内存限制 1/16 中较小的值，沿用[现有资格检查和超限回退](../../src/datafusion/shared.rs)。这是为限制小内存连接的缓冲开销选取的值，未对比例作调优。缓冲计入查询池，`Config::shared_subplan_limit(0)` 关闭。未调整底层适配器的默认值。

Q15 共享后的 CPU 换常量首次也显著变快，计算设备收益时必须两侧同时启用共享。三轮自动模式的换常量首次均更短，但第一轮共享后 Metal 首次从 1227 升至 1647 ms，第三轮 CPU 首次从 158 升至 206 ms。三轮里每轮共享后的 Metal 六次累计均比共享后的 CPU 慢。若暂以换常量首次差值估计后续每次节省约 33 ms，抵消首次约 739 ms 的差额约需再执行 23 次。未测量实际交叉点。只测了已知受影响的两题，不能据此推断全套查询无回退。

## 复现

沿用 [P0 数据准备](placement-p0-2026-12-21.md)。在仓库根目录执行以下命令，输出目录须不存在。

```sh
cargo build --release --locked --features metal --example tpch_connect
home="${CUBEREL_BENCH_HOME:-$HOME/Library/Caches/cuberel-bench}"
"$home/locked.sh" "$home/venv/bin/python" benchmarks/compare/sharing.py "$home/runs/connect-sharing"
```

用 `python3 benchmarks/compare/placement.py DIR --summarize` 分别复核 `default` 和 `disabled` 目录。
