# SSB SF10 直接寻址融合的 CPU 对照

用相同事实表列、维表映射、过滤顺序、混合进制分组码和整数聚合，在 Apple M1 上比较两种实现。映射已构建且缓冲区已常驻时，十题 CPU / Metal 墙钟时间的几何平均为 **3.00 倍**。逐进程计算为 3.04、3.07、2.97 倍。数据支持在此硬件上继续验证融合算子。产品端到端的 1.3 倍目标仍未验收。

| 查询 | CPU ms | Metal ms | CPU / Metal |
|---|---:|---:|---:|
| Q2.1 | 78.5 | 23.6 | 3.33 |
| Q2.2 | 72.5 | 23.7 | 3.06 |
| Q2.3 | 71.2 | 25.0 | 2.85 |
| Q3.1 | 66.0 | 24.0 | 2.75 |
| Q3.2 | 49.6 | 20.9 | 2.37 |
| Q3.3 | 41.7 | 20.0 | 2.08 |
| Q3.4 | 16.5 | 4.6 | 3.59 |
| Q4.1 | 98.2 | 28.3 | 3.46 |
| Q4.2 | 56.6 | 15.0 | 3.78 |
| Q4.3 | 41.9 | 13.2 | 3.19 |

[原始计时](benchmarks/placement-p1-2026-12-22/ssb/raw.jsonl)来自同一个 Swift 6.1.2 优化构建。每个新进程逐题同时准备两种实现的输入，双方各执行首次和五次重复，每对按题号和轮次交替先后，前一方完成后再开始另一方。表中取三个进程各自五次重复的中位数，再取中位数。首次单独保留。360 次执行全部对照[原有 DuckDB 参考值](benchmarks/product-device-placement-2026-12-21/fusion-sf10-arrow-manifest.json)核验每组精确和及计数。SF1 另做了原有 Metal 模式和配对模式的十题正确性检查。

- CPU 使用 8 个连续分区和每分区私有累加器，由系统调度实际线程。Metal 使用 128 个分片和原子加。双方都读取相同的共享缓冲区，计入清零、调度、等待、归并和结果字典构造。未计入编译、映射构建和加载。三轮 Metal 编译分别约 234、154、149 ms。
- CPU 实现是 Swift 标量查表，未校准最佳线程数、向量化或维表访问顺序。比较反映这两个具体实现的差异。现有 Cuberel CPU 执行器有不同的算法，不能用此处的 Swift CPU 时间替代实际产品基线。
- 沿用上轮 Arrow 快照生成的输入，`prepare_ms` 是清单中的历史构建时间。当前没有重测跨查询复用、映射失效或完整 SQL 执行。结果不支持在默认路径开启设备融合。

## 复现

按[原型说明](product-device-placement-2026-12-21.md)准备 SSB 数据。以下命令重新生成缓冲区、核验 DuckDB 答案并启动一次配对运行。复用同一份输入，单独运行生成的二进制再测两轮。已有相同清单和列文件时，可直接编译 `swiftc -O benchmarks/ssb/fusion_probe.swift -o BIN`，然后运行三次 `BIN OUT 5 128 8`。

```sh
home="${CUBEREL_BENCH_HOME:-$HOME/Library/Caches/cuberel-bench}"
"$home/locked.sh" "$home/venv/bin/python" scripts/bench_ssb_fusion.py SSB_DATA OUT --cpu-partitions 8
"$home/locked.sh" OUT/fusion_probe OUT 5 128 8
"$home/locked.sh" OUT/fusion_probe OUT 5 128 8
```
