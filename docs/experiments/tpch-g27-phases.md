# G27 首次与重复执行成本

QueryCostModel::for_phase 分开记录 First、Steady（默认）、Cached，共享容量上限。调用者须确认命中条件后才能选择 Cached。未知条件沿用原计划。示例的 --sequence 去掉每次调用前的两次隐式预热，按查询编号分首次和重复；加 --measured-placement 时首次单独记录，重复另取三次校准，不自动假设命中。TPCH_RESULTS_DIR 可保留与 DataFusion 逐行逐类型核对成功的结果。--sequence 单独使用不改变放置。

同时修复全局聚合在选中设备直连路径前就启动备用输入的问题。提前执行 CoalescePartitions 会启动多余的 join 工作，造成取消和计数滞留。现在只打开被消费的输入。CPU 和 Metal 的标量回归同时断言无多余请求、无取消、无资源滞留。相关 110 项集成测试与 10 项模型和注册检查通过。

## SF1 实测

M1 Metal，4 分区，release，输入 512、build 128 MiB。按关开开关关开顺序切换 256 MiB join 结果缓存，6 个新进程各按表中顺序连续执行每条 SQL 四次，计规划到收齐批次，排除生成和核对。每格为三进程中位数，末两次合并取中位数，单位 ms。仅 Q11 在进程启动后第一个执行。全部 [96 组配对结果](benchmarks/tpch-g27-phases.csv) 一致，peak 为共享资源累计高水位，缓存另列字节数。

|查询|关 首次 / 第二次 / 末两次|开 首次 / 第二次 / 末两次|
|---|---|---|
|Q11|248.19 / 27.74 / 11.12|249.48 / 8.09 / 7.64|
|Q15|68.19 / 8.20 / 8.19|67.04 / 8.29 / 8.32|
|Q3|148.86 / 24.56 / 24.29|142.95 / 4.72 / 4.57|
|Q18|106.49 / 54.24 / 52.06|111.96 / 4.72 / 4.54|

Q15 每次重复命中 24 个输入区间，未命中 join 结果缓存。其他三条开启时重复均有一次结果命中，首次没有稳定收益。独立 Host 诊断进程关闭结果缓存，Q11 三次 249.98 / 26.90 / 11.12 ms。后两次均命中两次 build，partsupp 探测均启动 4 次，define_calls 从 3 降到 0，join_probe_device_ns 跨并行分区合计从 71.33 降到 7.36 ms。额外成本集中在首次复用 build 后的探测，符合内核首次定义的特征。并行时间不能相加当作墙钟时间，未单独测出编译时间。

## 已知执行次数的成对测量

`QueryCostModel::for_executions(count)` 可选地比较一组相同查询在同一内存快照上的预计总时间，`count` 是含首次在内的非零执行次数。调用方分别通过 `for_phase(First)`、`for_phase(Steady)` 记录已经核验的原生 CPU 和适配器耗时，保持硬件、线程、输入和适配器配置相同。CPU 对照应匹配整条原生计划，适配器一侧可同时包含 CPU 改写和设备算子。

```rust
use cuberel::datafusion::{QueryCostModel, QueryCostPhase};
use std::num::NonZeroU32;

let model = QueryCostModel::new(16);
let first = model.for_phase(QueryCostPhase::First);
let steady = model.for_phase(QueryCostPhase::Steady);
// key 由 model.prepare(&original_plan) 在执行前取得。以下数字仅作示例。
assert!(first.record_key(&key, &[20], &[50]));
assert!(steady.record_key(&key, &[15], &[5]));
let view = model.for_executions(NonZeroU32::new(4).unwrap());
let options = options.with_query_cost_model(view);
```

每侧计算首次中位数加上后续次数乘稳态中位数。示例中四次均为 65 ns，平手选择原生 CPU。五次分别为 80 和 70 ns，选择适配器并保留正常的算子放置规则。返回值中的耗时为整个序列的预计纳秒数。视图只做选择，不能写入校准数据。一次执行只需首次样本，多次执行需要两种样本，缺失、被驱逐或总时间溢出时不做实测覆盖。

该策略没有改变默认连接，也不会从缓存容量推断命中。查询常量变化或更换快照后不能复用前一个键的记录。调用间隔和内存压力变化时，应重新测量对应条件下的稳态成本。不会用 `Cached` 的计时代替 `Steady`。
