# TPC-H G1：设备过滤、主机透传的行片段（2026-12-09）

[现状文档](tpch-status.md) 的 G1：独立的 Filter / Projection 片段（`CubeExec`）只能输出 Int32 / Float32 / Bool。TPC-H 事实表上的过滤（lineitem / orders 的日期范围、日期列比较）要把 Int64 键、Decimal、字符串原样传给上面的 join，所以全部留在 CPU。

## 合约

- **透传列**：片段的输出如果是 Int32 / Float32 / Bool 以外的类型，并且是一个普通输入列（`Column`），不再拒绝，而是透传：
  - 列不上传到设备；
  - 设备执行完过滤后，读回被选中的源行号（stable selection 的 indices，按源行顺序）；
  - 主机用 Arrow `take` 按行号取这些列。
- **适用类型**：Arrow `take` 支持的任何类型都可以透传，包括 Int64、Date32、Decimal128、Utf8、Utf8View 和嵌套类型。
- **类型一致**：透传列的类型必须与 DataFusion 的输出字段一致，并且没有扩展类型元数据。
- **与设备输出混排**：透传列和设备输出（Int32 计算、Bool 等）可以混排，按原输出顺序拼回。
- **至少一个设备过滤**：没有设备过滤的片段不接受透传（`fragment output <type> without a device filter`），因为设备上没有任何事可做。
- **计算输出仍被拒绝**：非 Int32 / Float32 / Bool 的计算输出照旧拒绝（`fragment output <type> computed`），例如 `k + 1`（Int64）。DataFusion 把它放在 FilterExec 之上的 ProjectionExec 里时，下面的 FilterExec 仍可单独成为片段，投影留在 CPU。
- **只有过滤的 pipeline**：所有输出都透传时，设备 pipeline 只剩过滤。`Pipeline` 现在接受这种形状，结果就是选择（行数，没有列）；`FusionMode::Required` 会拒绝它。完全空的 pipeline 仍是 `InvalidPipeline`。
- **合并请求**：有透传列的片段把连续的输入批次拼成一个请求，上限是 2^18 行和批次策略的 `max_request_rows` 中较小的那个。超过上限的下一个批次留到下一个请求。原因：这类片段在设备上只是几列上的谓词，源批次是 8192 行，每批一次设备往返时，往返本身占了绝大部分时间（SF 1 的 Q4 有约 900 个请求，单程约 0.4 ms）。分组聚合和 join 早就按 2^18 行合并；没有透传列的片段仍是一批一请求，行为不变。
- **内存记账**：透传列（字符串、decimal）不在按行估算的 workspace 里，输出批次用 `RequestLease::own` 按实际未持有的 buffer 字节精确记账。Utf8View 的 `take` 共享输入的 data buffer，而输入已被请求持有，所以不重复计入。
- **血缘**：D0 的值域和唯一性证明现在能穿过 `CubeExec`，即沿用原 Filter / Projection 子树。所以 join 构建端变成设备片段之后，构建端键唯一、行数上界和 D2 融合的前提都不会丢。

## 正确性

- `tests/datafusion_fragments.rs` 的 `passthrough`：
  - 数据：Int64、Date32、Decimal(15,2)、Utf8、Utf8View 列都带 NULL，三个批次，其中一个为空。
  - 场景：只有过滤（没有设备输出）、`IS NULL` 选择、空选择、全选择、设备与主机输出混排（Date32 和 Int64 谓词）、两个串联过滤（检查选择返回的是源行号）。
  - 与 DataFusion CPU 逐行比较，并比较 schema。
  - 另有两个留在 CPU 的形状：没有设备过滤的透传；计算出的 Int64 输出（只有它上面的投影留 CPU）。
- `tests/pipeline.rs`：只有过滤的 pipeline 的行数、谓词溢出错误照常报告、`Required` 融合被拒、空 pipeline 无效。
- `tests/datafusion_execution.rs`：原来断言“字符串透传留在 CPU”，现在断言透传上了设备；“计算出的字符串输出留在 CPU”改用 `upper(label)` 加一个设备不能求值的字符串过滤来覆盖。
- TPC-H SF 0.1（Metal，1 分区）：22 个查询与 DataFusion 一致。

## TPC-H 覆盖

SF 0.1、1 分区：

- 新增 16 个设备过滤片段，分布在 Q3、Q4、Q5、Q7、Q8、Q10、Q14、Q15、Q20、Q21。
- `FilterExec: fragment output Int64` 从 11 个降到 0。

还留在 CPU 的过滤是：

- 字符串谓词：G3，行片段还没接字典。
- 聚合结果上的比较：G5。

剩下的 `fragment output … without a device filter` 都是聚合之后的顶层改名投影，只作用于几行。

## 性能

SF 1，Metal，1 分区。测量时机器负载在 11–38（另一个 session 在测 Q6），数字只能看量级和同一时刻的相对关系。下表是同一轮里依次运行的结果，只列新增了设备过滤片段的查询：

| 查询 | DataFusion | 设备片段（合并请求） | 片段留 CPU（`--cpu-row-fragments`） |
|---|---|---|---|
| Q3 | 37 ms | 176 ms | 102 ms |
| Q4 | 41 ms | 96 ms | 48 ms |
| Q5 | 79 ms | 141 ms | 139 ms |
| Q7 | 171 ms | 499 ms | 414 ms |
| Q8 | 51 ms | 182 ms | 147 ms |
| Q10 | 75 ms | 174 ms | 142 ms |
| Q14 | 14 ms | 134 ms | 61 ms |
| Q15 | 26 ms | 251 ms | 108 ms |
| Q20 | 63 ms | 155 ms | 105 ms |
| Q21 | 202 ms | 601 ms | 516 ms |

不合并请求时（一批一请求），同样负载下 Q3 是 500–863 ms，Q4 是 432–443 ms，Q21 是 1166–5763 ms。

结论：

- 设备过滤片段仍比留在 CPU 慢 1.0–2.3 倍，与 `with_row_fragment_placement` 文档里独立行片段慢 1.7–2 倍的测量一致：每个请求都要上传谓词列，再读回行号。
- G1 本身不让这些查询更快，它的价值在于让事实表过滤成为设备区域，后续才能和 join 探测、聚合融合（L2）。
- 行片段默认放在设备上（`with_executor`），所以带这类过滤的查询在默认选项下会变慢。不想要的用户可以用 `with_row_fragment_placement(Placement::Cpu)` 留在 CPU；`examples/tpch` 的 `--cpu-row-fragments` 做的就是这个。
