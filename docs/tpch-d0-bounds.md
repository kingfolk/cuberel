# D0：join 之上的行数上界和值域

TPC-H 计划（[tpch-plan.md](tpch-plan.md)）的 D0 阶段。设备聚合需要两个规划期证明：输入行数的上界（决定分组表大小，以及 SUM 不溢出所需的 ≤ 2^32−1 行），和 decimal / 整数列的值域（B2 的区间证明）。在此之前两者都只能穿过过滤、列投影和交换算子，遇到 `HashJoinExec` 就停，A2 中 12 个查询因此报 `unknown_aggregate_bound`。实现在 `src/datafusion/lineage.rs`。

## 1. 值域

join 的每个输出值都来自某个输入列（或是 NULL），所以列的区间原样穿过 join：按 join 类型和 projection 找到输出列来自左边还是右边的哪一列，取那一列的区间。mark 列没有区间。过滤、列投影、交换算子同前。`range::source_ranges` 改为调用这个递归版本。

## 2. 唯一性

`unique(plan, cols)`：输出的这组列里没有两行（忽略含 NULL 的行）取值相同。证明不了就是 `false`。

| 算子 | 规则 |
|---|---|
| 内存快照 | 扫描快照（单个整型列用 `HashSet<i64>`，其余用 Arrow `RowConverter`）；遇到第一个重复就停 |
| 过滤、交换 | 保持 |
| 投影 | 只看纯列表达式，映射到输入列 |
| 内连接 | 选中的列都来自一边，且另一边的 join 键唯一（每行最多匹配一次）；要求 `NullEqualsNothing` |
| semi / anti | 保留那一边的唯一性 |
| 分组聚合（Single / Final） | 选中的列包含全部分组键 |

忽略 NULL 是对的：`NullEqualsNothing` 下 NULL 键不匹配任何行，不会让输出变多；`NullEqualsNull` 的 join 不参与证明。

扫描结果按被扫描数组的身份缓存（最多 256 项，满了清空）：同一次规划会对每次放置尝试重复询问，数组不可变；缓存项持有这些数组，所以地址在它存活期间不会被复用。

## 3. 行数上界

`row_bound` 新增两种节点（`lineage::join_bound`、`aggregate_bound`）：

- 内连接：构建端键唯一时是探测端的上界；否则探测端键唯一时是构建端的上界；否则是两边的乘积。
- semi / anti / mark：保留那一边的上界。
- left / right outer：另一边键唯一时是保留边的上界，否则保留边加乘积。full：两边之和加乘积。
- join filter 只会去掉匹配对，不提高上界。
- 分组聚合：输入的上界（乘以 grouping set 的个数）；无分组：每个输入分区一行。

所有运算都是 checked，溢出就报 `unknown_aggregate_bound`。乘积上界大于 2^32−1 时 SUM 仍然证明不了，留 CPU。

## 4. 效果

- SF 0.1、单分区：`unknown_aggregate_bound` 从 15 个候选降到 0。新上设备的：Q11、Q17、Q19 的全局聚合；`range_unproven` 从 9 降到 7（区间穿过 join）。其余 join 之上的分组聚合现在卡在类型上（`GROUP BY key must be Int32`：Q2、Q4、Q5、Q11、Q12、Q13、Q15、Q17、Q18、Q21、Q22，需要 B4 字符串编码和 C1 的分组 decimal SUM）。
- `COUNT(DISTINCT x)` 被 DataFusion 规划成分组聚合之上的全局聚合，外层现在有上界，会被放置（`tests/datafusion_global.rs` 的预期随之更新）。

## 5. 测试

`tests/datafusion_join.rs` 的 `bounds`：唯一 Int64 键（上界 = 事实表行数）、两列键、过滤后的构建端、重复的 Date32 键（上界 = 乘积）、join 套 join、分组子查询做构建端；以及 join 之上的全局聚合。CPU 与 Metal，结果与 DataFusion 一致。
