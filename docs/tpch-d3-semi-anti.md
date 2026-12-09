# D3：semi / anti join 上设备

这是 TPC-H 计划（[tpch-plan.md](tpch-plan.md)）的 D3 阶段。D1 的 `CubeHashJoinExec` 只接受内连接。D3 把它扩展到没有 join filter 的 `LeftSemi`、`LeftAnti`、`RightSemi` 和 `RightAnti`（`CollectLeft` 模式，`NullEqualsNothing`）。这几种 join 来自 SQL 的 `EXISTS`、`NOT EXISTS` 和 `IN`。构建端的收集、设备哈希表以及它在各个探测分区之间的共享，都沿用 D1。

## 1. 两种实现

DataFusion 会把较小的一侧放到构建端（左），所以 SQL 里同一个 `EXISTS` 可能变成 Left 型，也可能变成 Right 型。

**RightSemi / RightAnti**：输出探测端的行。
- 每个探测请求跑一次 D1 的 `Probe { unique: true }` kernel，读回每行的第一个匹配（没有匹配时为 `u32::MAX`）。
- 构建键有没有重复都可以用：kernel 找到第一个相等的键就停，只回答“有没有匹配”。
- 在主机上按这一列做 `filter_record_batch`：semi 保留有匹配的行，anti 保留没有匹配的行。
- 探测键为 NULL 的行永远没有匹配，所以 anti 会输出它们。这是 `NOT EXISTS` 的语义。

**LeftSemi / LeftAnti**：输出构建端的行。
- 新增 `Mark` kernel：每条 lane 处理一个探测行，沿探测链走过所有相等的构建行，把 `visited[构建行] = 1` 写进设备平面。所有写者写的是同一个值，所以不需要原子操作。
- `visited` 平面在构建时分配并清零（`DeviceJoinTable::visited`），每个构建行一个字。
- 每次 mark 结束后，在提交它的那个线程上做一次设备屏障（`synchronize`）。CubeCL 只按句柄的分配流做跨流对齐，所以由别的线程读之前，每个流必须自己确认写已完成。
- `Build` 记着还没结束的探测流数（取探测端分区数）。最后一个结束的流读回 `visited`，按构建行顺序输出：semi 输出被标记的行，anti 输出没被标记的行。其他流什么都不输出。
- 构建键为 NULL 的行从不进表、也不会被标记，所以 anti 会输出它们。

NULL-aware 的 anti join（`NOT IN`）以及带 join filter 的 semi/anti join 仍留在 CPU 上；后者属于 D4。

## 2. 与 D2 融合

分组聚合下面的 `RightSemi` / `RightAnti` 也走 D2 的融合路径（计划显示 `join_lookup=fused`）。
- 匹配标志照旧写成一个可空列：semi 的第一个谓词是 `NOT (flag IS NULL)`，anti 是 `flag IS NULL`。
- 这里只判断有没有匹配，所以不要求构建键唯一，`lookup` 在不带载荷列时允许有重复键的表。
- 匹配对不离开设备。

## 3. 测试

- `tests/join.rs` 的 `marks`：
  - 单列键和两列键，有 NULL 和无 NULL。
  - 三批探测累积标记，与 oracle 匹配到的构建行逐一比较。
  - 空探测和空构建两种边界。
- `tests/datafusion_join.rs` 的 `semi_anti`：
  - `EXISTS`、`NOT EXISTS` 和 `IN`，覆盖两侧作为构建端、重复构建键、两列键、Decimal 和 Date32 键。
  - 设备分组聚合和全局聚合下面的 semi/anti。
  - 探测端 1 个和 4 个分区；4 个分区时由最后结束的流输出构建行。
  - CPU 和 Metal 上都与 DataFusion 的结果逐行一致，四种 join 类型都要出现。
  - `NOT IN` 留在 CPU。
- `bounds` 的最后一个查询（分组子查询变成 `RightSemi`）现在也融合。

## 4. TPC-H 现状（SF 0.1）

- 设备 join：Inner 48 个，LeftSemi 3 个，RightSemi 2 个，LeftAnti 1 个，RightAnti 1 个。涉及 Q2、Q4、Q16、Q18、Q20、Q22。
- 留在 CPU 的 7 个 join 都属于 D4：
  - 6 个带 join filter：Q7、Q17、Q19、Q20 各一个，Q21 两个。
  - Q13 的 left outer join。
- 这些查询的聚合仍卡在类型线上（字符串和 Int64 分组键），所以 TPC-H 里还没有 semi 融合。
- 没有做性能测量：测量时机器负载在 50–80 之间。
