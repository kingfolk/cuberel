# D4：outer join 与 join filter

这是 TPC-H 计划（[tpch-plan.md](tpch-plan.md)）的 D4 阶段。D1 和 D3 之后，`CubeHashJoinExec` 仍会拒绝两类 join：outer join（Left / Right / Full），以及带 join filter 的 join。D4 把这两类都接到设备上：
- 处理所有 `CollectLeft`、`NullEqualsNothing` 的 hash join，join 类型可以是 Inner、Left、Right、Full、LeftSemi、LeftAnti、RightSemi、RightAnti，可以带或不带 join filter。
- 仍然留在 CPU 的只有三种：mark join、NULL-aware anti join（`NOT IN`）、键类型不是 Int32 / Date32 / Int64 / Decimal(≤18) 的 join。

重复构建键的内连接在 D1 已经支持（count、前缀和、expand 三遍）。D4 沿用这条路径，不需要改动。

## 1. 执行

没有 filter 的 semi/anti join 仍走 D3 的设备路径：Right 型取首个匹配，Left 型做 visited 标记。其余 join 每个探测请求都走同一条路径：

1. 用设备表读回所有匹配对，这一步沿用 D1。
2. 有 join filter 时，在主机上对这些对求值。
   - 按 filter 的中间 schema，用 `take` 从两侧取出 filter 引用的列，每 64K 对一块。
   - 求出的值为 NULL 或 false 的对被丢掉。
   - filter 由 DataFusion 的 `PhysicalExpr` 求值，所以任何类型都可以用，比如 Q20 里的 Float64、Q17 里的 Decimal 比较。
3. 留下的对按 join 类型产出：
   - Inner / Left / Right / Full：把留下的对 gather 成输出行。
   - Right / Full：本请求里没有留下任何对的探测行，补上 NULL 的构建端列后输出。
   - RightSemi / RightAnti（带 filter）：保留有（或没有）留下对的探测行。
   - Left / Full / LeftSemi / LeftAnti（带 filter）：在主机的 visited 位图（`Build.host_visited`）上标记留下的构建行。
4. 最后一个结束的探测流输出构建端的行，计数机制沿用 D3：
   - Left / Full：未标记的构建行，补上 NULL 的探测端列。
   - LeftSemi：已标记的构建行。
   - LeftAnti：未标记的构建行。

计划显示里，带 filter 的 join 标为 `filter=host_pairs`，outer join 标为 `gather=host_take`。

**G8 第五批更新**：LeftSemi / LeftAnti 的 filter 如果能翻译成设备程序，就在 Mark kernel 里逐对求值，不再读回匹配对，计划显示为 `filter=device_mark`。见 [G8 设备 join filter](tpch-g8-join-filters.md)。Q21 的两个 join 走这条路；Q17、Q20 的 filter 超出设备类型，仍按上面的步骤在主机上求值。

D2 融合只接受不带 filter 的 Inner、RightSemi、RightAnti。带 filter 和 outer 的 join 在聚合下面照常输出行，由聚合上传。

## 2. 测试

`tests/datafusion_join.rs` 的 `outer_filters`：
- Left、Right、Full outer join，两侧都当过构建端，有带 filter 的也有不带的。
- 带 filter 的 Inner、LeftSemi、LeftAnti、RightSemi、RightAnti，filter 跨两侧，涉及 Int32、Date32、Decimal 列。
- 一个仿 Q21 的自连接：重复键加不等式 filter，同一个查询里有 semi 也有 anti。
- outer join 和带 filter 的 join 放在设备分组聚合、全局聚合下面。
- 探测端 1 个和 4 个分区。
- CPU 和 Metal 上都与 DataFusion 逐行一致，而且要求上面九种类型组合都出现过。

`placement` 改为检查仍留在 CPU 的两种情况：字符串键和 `NOT IN`。

## 3. TPC-H 现状（SF 0.1）

- 62 个 hash join 全部在设备上：Inner 50 个，LeftSemi 6 个，LeftAnti 2 个，RightSemi 2 个，RightAnti 1 个，Left 1 个。其中 6 个带 join filter，在 Q7、Q17、Q19、Q20、Q21。
- 22 个查询的结果都与 DataFusion 一致（`tests/tpch.rs`）。
- 仍留在 CPU 的是 join 以外的算子：字符串、Int64 和多列分组键，Utf8View 列，浮点比较，以及部分投影表达式。这些属于类型线（B4 / C1 / C2）和表达式线。
- 没有做性能测量：outer join 和带 filter 的 join 仍要读回匹配对、在主机上 gather，收益要等设备上的 filter 求值和管线融合。

## 4. 未做

- 在设备上求值 join filter：filter 能编译成 cuberel 表达式时，可以在 expand 之后直接在设备上筛对。
- 让 outer join 进入 D2 融合：把未匹配行的 NULL 扩展做成 gather 的一部分。
- Partitioned 模式和多分区的构建端，属于 D5。
