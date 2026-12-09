# D1：设备上的等值 join

TPC-H 计划（[tpch-plan.md](tpch-plan.md)）的 D1 阶段。本文是这一步的合约：执行器层的 join 表、SQL 层的 `CubeHashJoinExec`、它们保证什么、不保证什么。

## 1. 执行器层：`Executor::join_table`

```rust
let table = executor.join_table(&JoinKeys { columns: vec![JoinKeyColumn::I64(&build_keys)], valid: None })?;
table.unique();                 // 构建端的有效键是否两两不同
let pairs = table.probe(&JoinKeys { columns: vec![JoinKeyColumn::I64(&probe_keys)], valid: Some(&probe_valid) })?;
// pairs.probe[i], pairs.build[i]：按探测行升序
```

- **键。** 一列或多列，每列 `I32`（也用于 Date32 的天数）或 `I64`（Decimal(p≤18) 缩放后的整数也走这里）。两端的列类型必须一致，否则 `probe` 返回 `InvalidJoin`。`valid[row] == 0` 表示这一行某个键列为 NULL：构建端不插入，探测端不匹配（SQL `=`）。
- **表。** 开放寻址、线性探测，容量是 2 的幂且不小于构建行数的两倍。每个槽是 `EMPTY` 或一个构建行号；每个有效构建行用一次 compare-exchange 占自己的槽，相同的键不合并，没有 lane 等待别的 lane。哈希是每个键字（I64 是低、高两个 U32 字）依次异或后做 fmix32。键只在探测时比较，比较的是常驻设备的构建端键平面，所以多列键、宽键不改表的布局。
- **重复检测。** 构建后再跑一个 kernel：每个有效构建行沿自己的探测链找另一个相同键的行，找到就给控制字加一。`join_table` 同步读回这个数，`unique()` 由此决定，探测开始前就知道。
- **探测。** 唯一表：一个 kernel，每个探测行写出第一个（也是唯一的）匹配，读回一个平面。有重复键：第一遍写每行的匹配数，主机上求前缀和，第二遍每行从自己的偏移写出匹配的构建行号。同一探测行的多个匹配按表内顺序，不保证按构建行号排序。
- **限制与预算。** 行数小于 `u32::MAX`；输出对数小于 `u32::MAX`；表、键平面和每次探测的平面都先过 `ResourceBudget`（`enforce`），超出时返回错误，不截断。

## 2. SQL 层：`CubeHashJoinExec`

`AdapterOptions::with_join_placement(Placement::Device)` 打开（默认 CPU）。替换满足以下全部条件的 `HashJoinExec`：

| 条件 | 不满足时 |
|---|---|
| `PartitionMode::CollectLeft`，构建端一个分区 | 留 CPU（`unsupported_join` / `partition_contract`） |
| `JoinType::Inner` | 留 CPU（left / semi / anti 是 D3、D4） |
| 没有 join filter，`NullEqualsNothing`，不是 null-aware，没有 fetch | 留 CPU |
| 每对键的类型相同，且是 Int32 / Date32 / Int64 / Decimal128(p≤18) | 留 CPU（`unsupported_type`） |
| `min_device_rows` 大于零时，探测端可证明的行数上界不小于它 | 留 CPU（`placement_policy`） |

执行：

- 构建端只收集一次，由同一次执行的所有探测分区共享（`tokio::sync::OnceCell`，经 `Weak` 挂在算子上：最后一个探测流结束时释放设备表和它占的 `device_bytes`）。
- 探测流把输入攒到 256K 行再发一次设备请求：主机上求键、上传、探测、读回匹配对。设备请求走适配器的准入门和资源租约，和其他设备算子一样。
- 输出列按 join 的 projection 用 Arrow `take` 从构建批和探测批里取，所以任何列类型（Utf8、Utf8View……）都能原样通过。输出按 `batch_size` 切批。
- 输出顺序：探测行升序（保持探测端顺序，和 DataFusion 对 CollectLeft 内连接的声明一致），所以 plan properties 直接沿用原 `HashJoinExec` 的。
- DataFusion 55 的动态过滤：替换后 `HashJoinExec` 不再运行，推到探测端的动态过滤表达式保持初始的 `true`，结果不变，只是少了这项裁剪。
- 运行时错误（预算、设备错误）直接报错，不回退 CPU 重跑。

## 3. 验证

- `tests/join.rs`：执行器层对照主机上的哈希 join：唯一键、重复键、两列键、NULL 键、`-1` / `i64::MIN` / `i64::MAX` 等边界值（`-1` 的两个字与 `EMPTY` 同位模式；表里存的是行号，不受影响）、空构建端、空探测端、全 NULL 构建端、类型不一致。CPU 与 Metal。
- `tests/datafusion_join.rs`：同一 SQL 在 DataFusion 与适配器上逐行比对（排序后），1 / 4 分区：Int64、两列、Date32 重复键、Decimal 重复键、join 之上的 CPU 聚合、两层 join、只输出构建端列、`count(*)`；不支持的 join（left、带 filter、字符串键）留 CPU 且结果一致。CPU 与 Metal。
- `tests/tpch.rs`：打开 join 放置后，22 个查询在 CPU 与 Metal、1 / 4 分区上与 DataFusion 一致。SF 0.1 单分区下 50 个 CollectLeft 内连接中 48 个上设备，剩下 2 个带 join filter（Q7、Q19）。

## 4. 不在 D1 范围内

- 性能：D1 的单独 join 每个探测请求都要上传键、读回匹配对、在主机上 gather，预期不比 DataFusion 的 CPU join 快；它的价值在于 D2 的融合管线（过滤 → 查表 → 聚合在一个 kernel 里，匹配对不离开设备）。默认放置因此仍是 CPU。
- join 之上的聚合行数上界（D0）、semi / anti（D3）、left outer 和带 filter 的 join（D4）、Partitioned 模式（D5）。
- 放置报告里还没有 join 的拒绝原因（不支持的 join 留 CPU 时不出现在 `candidates left on CPU` 里）。
