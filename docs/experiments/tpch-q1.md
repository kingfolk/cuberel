# TPC-H Q1 达到 L2（C2 收尾）

[TPC-H 规划](tpch-plan.md)里 Q1 的验收：扫描 → Date32 过滤 → decimal 表达式 → 两个字符串键的 GROUP BY 整个是一个设备算子（`CubeGroupAggregateExec`），结果与 DataFusion CPU 逐位一致。它建立在下面几部分之上：

- [B1 / B2 / C1](tpch-b1-b2-c1.md)：Date32、decimal 的值域证明，以及精确的宽 SUM；
- [B4 字符串字典](../design/sql-strings.md)；
- [C2 多列键](../design/gpu-group-by.md#多列键c2)。

这里只描述新增的两部分：计算列投影的代入和 decimal AVG。

```text
SortExec: expr=[l_returnflag@0 ASC NULLS LAST, l_linestatus@1 ASC NULLS LAST]
  ProjectionExec: expr=[l_returnflag@0 as l_returnflag, ..., count(Int64(1))@9 as count_order]
    CubeGroupAggregateExec: keys=2, string_keys=2, aggregates=..., filters=1, ...
      DataSourceExec: partitions=1, partition_sizes=[...]
```

## 计算列投影

DataFusion 把 Q1 的公共子表达式 `l_extendedprice * (1 - l_discount)` 放进聚合下面的一个 ProjectionExec（`__common_expr_1`）。在这之前，聚合区域只吸收过滤和纯列投影，遇到计算列投影就停下：下面的过滤留在 CPU，键列成了 CPU 过滤后的新数组，查不到快照字典。

现在区域向下走时，计算列投影也一并吸收：

- 区域里每一列都表示成源上的一个表达式。纯列映射只是换位置；计算列投影把它的表达式代入上层引用它的地方（键、参数、谓词）。代入前后，类型和可空性必须完全一致。
- 代入以后，同一个表达式每用一次就算一次（Q1 里 `__common_expr_1` 被两个 SUM 用到，kernel 里算两次）。所以投影里的表达式必须是确定性的；带 volatile 函数的投影不代入。
- 投影里没有被任何键、参数或谓词用到的列不会被计算。DataFusion 的投影下推通常已经把这类列去掉了。
- **退回**：代入后的区域放不上设备时（例如 Int32 加法证明不了不溢出），再按原来的边界试一次：在第一个计算列投影处停下，这个投影在 CPU 上算，聚合读它的输出。这样不会因为代入而丢掉原来能放上设备的聚合。两次都失败时，报告的是代入那一次的原因，因为它更接近真正缺少的能力。

## decimal AVG

DataFusion 55.2 的 decimal AVG（`DecimalAverager`）：

- 结果类型是 `Decimal128(min(38, p + 4), min(38, s + 4))`；
- 求和类型由 `p + 13` 决定：`p + 13 ≤ 18` 用 Decimal64，`≤ 38` 用 `Decimal128(38, s)`，否则用 Decimal256；
- 结果 = `sum × 10^(ts − s) / count`，整数除法向零截断；超出结果精度时报 `Arithmetic Overflow in AvgAccumulator`；
- 没有非 NULL 值时结果为 NULL。

设备上的做法（实现来自 C1，见 [B1 / B2 / C1](tpch-b1-b2-c1.md) 的 C1 一节）：

- 参数和宽 SUM 一样，是一个 I64 程序（值域要能证明放得下 I64）。拆成高、低两个 I32 半字，再加一个 COUNT，全局和分组路径直接复用。
- host 上把状态合成精确的 I128 和，再按上面的公式算平均值，包括截断方向和精度检查。
- 只要结果类型与上面一致就接受，不区分 DataFusion 内部用 Decimal64、Decimal128 还是 Decimal256 求和：行数上界 ≤ 2^32 时，p ≤ 5 的 Decimal64 和不会溢出，I64 参数的和也总在 I128 内，所以三种求和都等于精确和。
- 整数 AVG 是 `AVG(CAST(x AS Float64))`：只有 `行数上界 × max|x| < 2^53` 时放上设备，此时任何累加顺序的浮点部分和都精确，结果逐位一致；否则 `range_unproven`，留在 CPU。浮点参数的 AVG 留在 CPU。

## 测试

`tests/tpch_q1.rs`，CPU 后端用 SF 0.001，Metal 用 SF 0.01，每个查询都跑 1 和 4 分区：

- Q1 在默认选项、throughput 选项和关闭融合三种设置下，与 DataFusion 的结果（行、顺序、schema）完全一致。计划里只有一个 `CubeGroupAggregateExec: keys=2, string_keys=2`，没有 FilterExec、`__common_expr` 投影和 DataFusion 的 AggregateExec。
- decimal AVG：
  - 正负值混合（检查截断方向）、带 NULL、空选择（结果为 NULL），全局和分组都测；
  - decimal 表达式作为参数；
  - Decimal256 求和、Decimal64 求和和整数 AVG 也上设备，结果与 CPU 一致。
- 代入：
  - 能证明的 Int32 表达式被代入，计划里没有 `__common_expr`；
  - 证明不了的 `big + 7` 退回到原来的边界，聚合仍在设备上。

```sh
cargo test --release --locked --all-features --test tpch_q1
```

## 时间

用 `examples/tpch.rs` 在 Metal、SF 0.1（lineitem 600572 行）上跑一次 Q1，测量时负载约 13–20：

| 分区 | DataFusion | 设备 |
|---:|---:|---:|
| 1 | 26.4 ms | 33.6 ms |
| 4 | 13.1 ms | 33.1 ms |

Q1 正确地放到了设备上，600572 行全部由一个 `CubeGroupAggregateExec` 处理，但还没有比 DataFusion 快。原因和 C2 基准一样：设备时间基本不随分区数变化，主要花在上传和 launch 上（见 [gpu-group-by-c2.md](benchmarks/gpu-group-by-c2.md)）。上面是单次运行的数字，不能当作基准结果。

```sh
cargo run --release --locked --all-features --example tpch -- metal 0.1 4 1
```
