# TPC-H 全部 22 个查询的支持规划（2026-12-08）

## 1. “支持”分几级

cuberel 是 DataFusion 的物理计划改写器：认不出的算子留在 CPU 上，所以今天 22 个查询理论上都能跑完，只是几乎全部在 CPU 上。规划按下面四级衡量，每个查询单独打级别：

| 级别 | 含义 | 验收 |
|---|---|---|
| **L0 正确** | 开启适配器（所有放置选项打开）后结果与 DataFusion CPU 完全一致，不报错 | 22 个查询，SF 0.1 / 1，CPU 与原生 Metal 后端 |
| **L1 主扫描上设备** | 事实表（lineitem / orders / partsupp）的扫描、过滤和直接在其上的聚合在设备上 | EXPLAIN 中对应 `Cube*Exec` 存在，放置报告无拒绝 |
| **L2 整条事实表管线上设备** | 事实表从扫描到聚合（含中间的 join）在一个或几个设备区域里完成，中间结果不回到 Arrow | 设备区域之间没有 Arrow 边界；剩下的 CPU 部分只处理维表和聚合后的小结果 |
| **L3 更快** | SF 1 / SF 10 上 warm 时间低于 4 分区 DataFusion | 按 [next-stage §6](metal-performance-next-stage.md) 的协议测量 |

目标是 22 个查询全部 L2；L3 逐个争取，不作为整体承诺。

## 2. 现状与差距

现在设备上能做的（见 [SQL 语义](../design/sql-semantics.md)、[SQL GROUP BY](../design/sql-group-by.md)）：

- 类型：Int32、Float32（浮点运算本身留在 CPU）、Bool（只作结果）。
- 表达式：checked I32 加、乘，比较，AND / OR / NOT，IS NULL。DataFusion 默认的**环绕**整数运算一律留在 CPU（`semantic_mismatch`）。
- 算子：过滤 / 投影链；全局 COUNT / SUM(I32) / MIN / MAX；单个 Int32 键的 GROUP BY（需显式开启，E3 起键、参数、谓词融合进哈希 kernel）。
- 输入：行数上界必须从 MemTable 快照证明。

TPC-H 用到而现在没有的，按出现频率排列：

| 能力 | 用到的查询 | 说明 |
|---|---|---|
| Decimal128(15,2) 列与运算 | 除 Q4、Q13、Q16、Q21、Q22 外几乎全部 | 价格、折扣、税、数量；`price * (1 - disc) * (1 + tax)` |
| 字符串（Utf8 / Utf8View） | 全部 | 等值、IN、LIKE、SUBSTRING，分组键和输出列 |
| Int64 键 | 全部有 join 的查询 | tpchgen-arrow 的主外键是 Int64 |
| Date32 比较、EXTRACT(YEAR) | Q1、Q3–Q8、Q10、Q12、Q14、Q15、Q20；EXTRACT：Q7–Q9 | INTERVAL 运算已被 DataFusion 常量折叠 |
| 减法、CASE、IN 列表、BETWEEN、CAST | Q1、Q8、Q9、Q12、Q14、Q16、Q19、Q22 | BETWEEN 在物理计划里已是两个比较 |
| 多列分组键、AVG、COUNT DISTINCT | Q1、Q3、Q7、Q9、Q10、Q16、Q18、Q20 | DataFusion 的 `SingleDistinctToGroupBy` 会把单个 COUNT DISTINCT 改写为两层分组 |
| 内连接 | 除 Q1、Q6 外全部 | 绝大多数是主外键连接 |
| semi / anti / left outer 连接 | Q4、Q13、Q16、Q18、Q20、Q21、Q22（Q2、Q17 去相关后也会出现） | Q21 带不等值过滤 `l2.l_suppkey <> l1.l_suppkey` |
| 排序 / Top-K | 除 Q6、Q14、Q17、Q19 外全部 | 几乎都作用在聚合之后的小结果上 |
| 标量子查询（交叉连接 1 行） | Q11、Q15、Q22 | 一侧只有 1 行，留 CPU 无代价 |

两个观察决定了路线：

1. **TPC-H 的内连接几乎都是“构建端键唯一”的主外键连接。** 构建端键唯一时，连接就是一次查表：每个探测行最多一个匹配，输出不放大，可以和过滤、聚合融合进同一个 kernel（E3 的延伸）。join 后的过滤条件（Q7 的国家对、Q17 的 `qty < 0.2 * avg`、Q19 的大 OR）在融合 kernel 里只是普通谓词。
2. **字符串运算大多落在小维表上。** LIKE、SUBSTRING 主要作用于 part、supplier、customer、nation（构建端），事实表上的字符串列（l_returnflag、l_linestatus、l_shipmode、l_shipinstruct、o_orderpriority）基数都很低。例外只有 Q13 的 `o_comment NOT LIKE`。所以“字符串一律字典编码，字符串函数在 host 上对字典求值”就够用，不需要设备端字符串 kernel。

## 3. 关键设计

### 3.1 字典编码的字符串

- 快照时把每个 Utf8 / Utf8View 列编码为 `I32` 码 + 字典（复用 [输入缓存](benchmarks/sql-input-cache.md) 的跨查询缓存，按快照缓存一次）。NULL 仍走有效性位图。
- **等值 / IN**：在 host 上把字面量映射成码（不在字典里的字面量就是恒假），设备上比较码。
- **LIKE、SUBSTRING 等函数**：在 host 上对字典的每个值求一次，得到 `码 → bool` 或 `码 → 新码` 的查找表，作为只读平面上传，kernel 里一次 gather。字典大小等于不同值数：低基数列极便宜；o_comment 这类几乎每行不同的列，代价与 CPU 扫描一次相当，但结果可按（列，模式）缓存。
- **分组键和输出列**：设备上按码分组，读回时用字典解码成原来的 Arrow 类型（延迟物化）。字典按值排序，则码的顺序就是字符串顺序，ORDER BY 字符串列也可以直接比码。
- 语义风险：Utf8 与 Utf8View 的输出类型必须与 DataFusion 计划一致；比较需要按字节序（DataFusion 的默认），排序字典按字节序构建。

### 3.2 Int64、Date32 与 Decimal

- **Int64**：Metal 的 MSL 支持 64 位整数运算（CubeCL `metal/properties.rs` 注册了 I64），但**没有 64 位原子加**。I64 作为表达式类型直接用；需要原子累加的地方继续用 u32 分段 + 进位（GB1 的 SUM 方案）。
- **Date32**：就是 I32 天数，只是一个逻辑类型标记。EXTRACT(YEAR) 用纯整数的 civil-from-days 算法在设备上算。
- **Decimal128(p, s)，p ≤ 18**：用按比例缩放的 I64 表示。加减先对齐 scale，乘法 scale 相加，结果的 precision / scale 必须与 DataFusion 推出的类型完全一致（例如 Decimal(15,2) × Decimal(15,2) → Decimal(31,4)，结果类型 precision 超过 18，但值本身仍要证明落在 I64 内）。
- **值域证明代替 checked 模式**：DataFusion 的 TPC-H 表达式都是默认（环绕）语义，今天的规则会把它们全部留在 CPU。新增一个值域分析：从快照里每列的 min / max（构建快照时顺带算出）沿表达式树向上推区间，能证明**不可能溢出**时，环绕和 checked 等价，就放到设备；证明不了才留 CPU。运行时绝不回退 CPU 的原则不变。
- **除法**：AVG 的最终除法和 Q8、Q14 的比值都发生在聚合之后的几行上，留 host，用 arrow 的 decimal 除法核与 DataFusion 保持相同的舍入。

### 3.3 聚合扩展

- **SUM(decimal) → 128 位累加**：Q1 的 `sum_charge` 每行约 1e11（scale 6），SF 100 时总和超过 I64。全局与分组 SUM 都用 4 个 u32 分段原子加（逐段进位），在设备上精确到 2^128。
- **AVG** = SUM + COUNT，host 上按 DataFusion 的结果类型（Decimal(15,2) 的 AVG 是 Decimal(19,6)）做除法。
- **MIN / MAX(I64 / decimal)**：没有 64 位原子 min / max（只在 Apple9+ 有），用“先比高 32 位再 CAS 低 32 位”的双字 CAS 循环，或者对低基数先在 threadgroup 内归约。先测量再选。
- **多列键（GB5）**：所有键编码成定宽的若干个 u32 字（I32 码 / Date32 一字，I64 两字，NULL 用一个位图字），哈希表的键平面变成 `C × W` 字，CAS 认领第一个字后写剩余字（需要“写入中”状态，或者用整行 key 的 64 位哈希作为认领字再比较全键）。Q1 的两个单字符键可以打包进一字，作为快速路径。

### 3.4 Join

按难度分三层，前两层覆盖绝大多数查询：

| 层 | 形状 | 设备实现 | 覆盖 |
|---|---|---|---|
| **J1 唯一键查表** | 内连接，构建端（CollectLeft）键唯一，单列或多列等值键 | 构建端上传，CAS 建表时检测重复；探测端每行查一次，得到构建行号，按需 gather 构建端列 | Q3、Q5、Q7–Q12、Q14、Q17、Q19 等的全部内连接 |
| **J2 存在性** | left semi / left anti，可带 join 过滤 | 构建端只建键集合（无过滤时）或带行链（有过滤时，找到第一个满足的匹配就停） | Q4、Q16、Q18、Q20、Q21、Q22，以及 Q2、Q17 去相关后的形状 |
| **J3 一般连接** | 构建端键重复的内连接、left outer | 两遍：第一遍数匹配并前缀和，第二遍写出（探测行号，构建行号）对；outer 用匹配位图补 NULL 行 | Q13；以及 J1 运行时发现重复键时的退路 |

- **重复键的判断发生在探测开始之前**：建表时设备上发现重复，就在同一个算子里切换到 J3 的布局，仍在设备上，不违反“不在 CPU 重跑”的原则。
- **构建端留在 CPU 也可以**：维表的过滤（LIKE、IN、国家名）在 CPU 上算完，只把键和后面要用的列上传。L2 只要求事实表管线在设备上。
- **J1 的输出行数上界 = 探测端行数上界**，所以下游聚合的上界证明可以继续传递。J3 的上界用第一遍的计数（一次同步读回）。
- 只接受 DataFusion 已经选好的构建端和 join 顺序，不重排。`target_partitions > 1` 时 DataFusion 可能选 `Partitioned` 模式，第一版只接 `CollectLeft`，Partitioned 在 D5 处理（或者在构建端小于阈值时由 DataFusion 自己选 CollectLeft）。

### 3.5 融合管线（L2 的关键）

今天每个 `Cube*Exec` 都是“Arrow 进、Arrow 出”。join 之后如果先导出 Arrow 再交给 `CubeGroupAggregateExec`，中间要把放大后的列全部读回再上传，GPU 的优势就没了。

新增 `CubePipelineExec`，替换一整棵子树：

```
[Projection/Filter]* ← HashJoin(CollectLeft, 唯一键)* ← [Projection/Filter]* ← 事实表扫描
         ↑ 构建端（CPU 子计划 → 上传 → 设备哈希表）
```

- 每个 J1 连接变成 kernel 里的一步“查表 + gather”；它们之间的过滤和投影就是普通表达式；顶上可以接分组聚合（E3 的哈希 kernel）、全局聚合，或者直接导出 Arrow。
- 执行顺序：先把所有构建端子计划跑完并在设备上建表，再流式处理事实表请求。
- J2（semi / anti）也可以作为管线里的一步（查表后得到一个布尔值，就是一个谓词）。J3 会放大行数，是管线的断点：它的输出以设备常驻的行号对形式交给下一段管线，不经过 Arrow。

## 4. 阶段与交付

每个阶段一个或几个 PR，沿用现有节奏：先功能与正确性测试，接入 SQL 的阶段再做筛选。

| 阶段 | 内容 | 依赖 | 验收 |
|---|---|---|---|
| **A1 TPC-H 基线（已完成）** | `tpchgen` / `tpchgen-arrow` 生成 SF 0.01 / 0.1 / 1 的 Arrow 数据进 MemTable；22 个查询的 SQL；测试与 DataFusion CPU 按输出顺序逐行比对（schema、decimal 精确值）；`examples/tpch.rs` 按查询打印计划、放置报告和时间 | 无 | 22 个查询在 CPU / Metal 上 **L0**；修掉开启适配器后出现的任何报错或结果差异 |
| **A2 覆盖率报告（已完成）** | 每个查询列出设备区域、拒绝原因（按 `Unsupported` 代码聚合）和设备上处理的行数占比 | A1 | 一张 22 行的表，作为后续每个 PR 的回归基线 |
| **B1 Int64 / Date32（已完成，EXTRACT 除外）** | 类型系统、Arrow 适配、比较、加减乘、CAST Int32→Int64；EXTRACT(YEAR) | A1 | 语义测试；SQL 测试 |
| **B2 值域分析 + Decimal（已完成）** | 快照列 min / max；区间传播；接受可证明不溢出的环绕运算；Decimal(p≤18) 缩放 I64 的加、减、乘、比较、rescale CAST；补上减法节点 | B1 | 与 DataFusion 结果类型、值逐一一致；证明不了的表达式留 CPU 并给出原因 |
| **B3 表达式补全** | CASE WHEN（原计划 E1）、IN 列表、NOT、BETWEEN 形状验证 | B2 | 未选分支不报错；NULL 行为 |
| **B4 字典字符串（已完成，SUBSTRING 查找表除外）** | 快照字典编码与缓存；等值 / IN；host 求值的 LIKE / SUBSTRING 查找表；读回解码 | A1 | Utf8 与 Utf8View；NULL；字面量不在字典中 |
| **C1 decimal 聚合（已完成）** | 128 位 SUM、AVG、I64 / decimal MIN / MAX，全局与分组 | B2 | **Q6 达到 L2** |
| **C2 多列键与 I64 键（GB5）（多列键、字符串码键、decimal AVG 已完成，Q1 达到 L2；I64 键未做）** | 定宽多字键；字符串码作键；SQL 接入 | B4、C1 | **Q1 达到 L2**；Q15 的 lineitem 聚合 L1 |
| **D0 join 之上的行数上界（已完成）** | 值域、唯一性、行数上界穿过 join：内存快照扫描证明键唯一，内连接按构建端键唯一传递探测端上界，semi / anti 取保留边，分组聚合取输入上界；见 [D0](tpch-d0-bounds.md) | B1 | SF 0.1 下 `unknown_aggregate_bound` 15 → 0；Q11、Q17、Q19 的全局聚合上设备 |
| **D1 查表 join（已完成）** | 独立的 `CubeHashJoinExec`（CollectLeft，内连接，无 join filter，单 / 多列 Int32 / Date32 / Int64 / Decimal(p≤18) 键），行号哈希表；重复键也正确（两遍：计数、写出），表在构建时报告键是否唯一；输出列在主机上用 Arrow `take` 取，任意列类型；见 [D1 合约](tpch-d1-join.md) | B1 | 正确性；SF 0.1 单分区下 50 个 CollectLeft 内连接中 48 个上设备（另 2 个带 join filter：Q7、Q19），22 个查询结果不变（L1） |
| **D2 融合管线（第一部分已完成）** | 分组聚合与其下的唯一键查表融合：探测、取构建端列都在设备上，匹配对不读回；见 [D2](tpch-d2-fused-lookup.md)。未做：全局聚合融合、多层查表在一个 kernel 里 | C2、D1 | Q3、Q5、Q7、Q8、Q9、Q10、Q11、Q12、Q14、Q17、Q19 **L2**（依赖类型线：分组键目前都卡在 `GROUP BY key must be Int32`） |
| **D3 semi / anti（已完成，无 join filter 部分）** | Right 型：首个匹配 + 主机过滤；Left 型：设备 visited 标记，最后一个探测流输出；分组聚合下的 Right 型融合进 D2；见 [D3](tpch-d3-semi-anti.md)。带 join filter 的归 D4，`NOT IN`（NULL-aware）留 CPU | D2 | Q2、Q4、Q16、Q18、Q20、Q22 的 semi / anti 上设备（SF 0.1：7 个）；聚合仍待类型线 |
| **D4 一般连接（已完成）** | Left / Right / Full outer 与所有类型的 join filter：读回匹配对、主机求 filter、主机 visited 标记，最后一个探测流输出构建端行；重复键内连接沿用 D1；见 [D4](tpch-d4-outer-filters.md)。未做：设备上求 filter、outer 融合 | D2 | SF 0.1 的 62 个 hash join 全部上设备（Q7、Q13、Q17、Q19、Q20、Q21 补齐）；查询级 L2 仍待类型线 |
| **D5 多分区** | Partitioned 模式的 join、多分区输入合并 | D4 | 默认 `target_partitions` 下的放置不退化 |
| **E 性能** | Top-K（只有在 Q3 / Q18 证明有收益时才做）；默认开启的门槛；SF 10 | D4 | 逐查询 L3 报告 |

按查询看解锁顺序：

| 查询 | 解锁 L2 的阶段 | 主要依赖 |
|---|---|---|
| Q6 | C1 | decimal 比较 / 乘法、Date32、全局 128 位 SUM |
| Q1 | C2 | 减法、decimal 乘法链、两个字符串键、AVG |
| Q3、Q5、Q10 | D2 | I64 键查表、多列分组键（Q10 含 customer 的高基数字符串，按码分组） |
| Q7、Q8、Q9 | D2 | EXTRACT(YEAR)、CASE（Q8）、多列 join 键（Q9 的 partsupp）、join 后的 OR 过滤（Q7） |
| Q11、Q12、Q14、Q17、Q19 | D2 | HAVING 标量（Q11，CPU）、IN + CASE（Q12）、LIKE 查找表（Q14）、聚合结果作构建端（Q17）、大 OR 过滤（Q19） |
| Q15 | C2（聚合）/ D2（与 supplier 连接） | 同一聚合被 DataFusion 计算两次 |
| Q2、Q4、Q16、Q18、Q20、Q22 | D3 | semi / anti；COUNT DISTINCT 改写后的两层分组（Q16）；SUBSTRING 查找表（Q22） |
| Q13、Q21 | D4 | left outer + `NOT LIKE`；带不等值过滤的 semi / anti |

### 4.1 并行分工

依赖链：A1 → A2；B1 → B2 → C1；B4 + C2 → Q1；C2 + D1 → D2 → D3 → D4。最长的是 join 链，D1 应尽早开始。按改动的文件划分，下面四条线可以同时进行，各自一个 worktree、一个 PR 序列：

| 线 | 阶段 | 主要文件 | 独立的理由 |
|---|---|---|---|
| ① 基线 | A1 → A2 | 新增 `tests/tpch.rs`、`examples/tpch.rs`、`examples/support/tpch.rs`、`benchmarks/tpch` | 只新增测试与示例 |
| ② 类型与表达式 | B1 → B2 → B3 | `schema.rs`、`expr.rs`、`emitter.rs`、`datafusion/capability.rs` | 表达式核心集中在这一条线 |
| ③ 多列键 | C2 执行器层（先多个 I32 键），B1 合并后加 I64 键，再接 SQL | `group.rs`、`group_kernel.rs`、`datafusion/group.rs` | I32 多键不依赖新类型 |
| ④ 查表 join | D1 执行器层（先 I32 键），B1 合并后加 I64 键，再接 SQL | 新增 `join.rs`、`join_kernel.rs` | 新文件为主，只复用哈希表的 fmix / CAS 约定 |

暂不并行的：B4 改 `capability.rs` 和 Arrow 适配，与线 ② 冲突，等 B1 合并后作为第五条线；C1 的全局部分依赖 B2、分组部分与线 ③ 冲突，等 B2 和 C2 合并后做；D2 及以后需要 C2 和 D1。

### 4.2 A1 / A2 结果

见 [TPC-H 基线](benchmarks/tpch-baseline.md)。22 个查询在 SF 0.01 / 0.1 / 1、1 / 4 分区、CPU / Metal 上全部 L0；DataFusion 依赖需要加上 `datetime_expressions` 和 `unicode_expressions`。目前没有任何算子上设备。两个影响后续阶段的发现：Date32 / Decimal 的比较被归为浮点比较（B1 / B2 要先把它们分出来），以及 join 之上的聚合缺少行数上界（新增 D0）。

### 4.3 B1 / B2 / C1 结果

见 [B1 / B2 / C1 契约](tpch-b1-b2-c1.md)。**Q6 达到 L2**：整个区域是一个 `CubeAggregateExec`，1 / 4 分区、默认与 throughput 选项下与 DataFusion CPU 逐位一致（`tests/tpch_q6.rs`）。I64 是输入与中间类型（环绕运算），Date32 按 I32 天数、Decimal128 按未缩放 I64 绑定；值域来自 MemTable 快照的列 min / max，证明不了的环绕或 decimal 运算留 CPU（`range_unproven`）。精确宽 SUM 拆成高 / 低两个 I32 半字的 SUM 加 COUNT，在 host 合成 I128，全局与分组路径都直接复用。C1 的后半部分补上了 AVG（decimal 按 DataFusion 的截断除法；整数 AVG 在能证明部分和低于 2^53 时精确等于 f64 结果）、Date32 / I64 / decimal 的 MIN / MAX（值域跨度小于 2^32 时偏移成 I32），并让聚合区域吸收计算列投影（Q1 的公共子表达式）。Q1 的聚合部分按整数键分组已在设备上逐位一致；真正的 Q1 还差两个字符串键（B4 / C2）。未做、移到后续阶段：EXTRACT(YEAR)（随 Q7–Q9）、I64 表达式输出平面（投影片段里的 Int64 / Date32 / Decimal 输出仍在 CPU）。

### 4.4 B4 / C2 结果

- **C2 执行器层**：1 到 16 个 I32 键的宽键哈希表（标签 + 键字，“写入中 / 就绪”两态），局部预聚合、扩容、压缩读回和融合 kernel 都支持多列键，见 [GROUP BY §多列键](../design/gpu-group-by.md#多列键c2)。没有采用“两个单字符键打包进一字”的快速路径：Q1 形状里设备 1 分区和 4 分区几乎一样快（39.4 / 41.1 ms），瓶颈不在键的比较上。
- **B4**：快照字典（按字节排序，按快照缓存，执行时按缓冲区地址复用编码）、单列字符串谓词在字典上求值成码区间、字符串列作分组键并在读回时解码，见 [字符串](../design/sql-strings.md)。字符串谓词交给 DataFusion 在字典上求值，所以 LIKE / ILIKE / `substr(...) = ...` 不需要单独的查找表；`SUBSTRING(...)` **作为分组键**的“码 → 新码”查找表（Q22）还没做。
- **SQL**：分组聚合接受 1 到 16 个键（Int32 表达式或字符串列）。[测量](benchmarks/gpu-group-by-c2.md)：6M 行的 Q1 形状（Int32 数值列）设备 4 分区 41.1 ms，DataFusion 4 分区 32.0 ms（1.28 倍）；1 分区时设备是 DataFusion 的 0.34 倍。
- **覆盖率**（[SF 0.1，Metal，1 分区](benchmarks/gpu-group-by-c2-2026-12-08/tpch-coverage-metal-sf0.1-p1.md)，与 [A2 基线](benchmarks/tpch-baseline-2026-12-08/metal-sf0.1-p1.md) 比较）：“GROUP BY needs exactly one plain key”的 9 个拒绝（Q1、Q3、Q7、Q9、Q10、Q16、Q18、Q20）全部消失，这些聚合现在停在下一个原因上（join 之上没有行数上界、Int64 / Decimal）。设备上的算子数仍为 0，22 个查询结果全部一致。
- **Q1 达到 L2**（[Q1 契约](tpch-q1.md)）：在 B1 / B2 / C1 的基础上，聚合区域现在把计算列投影代入键、参数和谓词（之前 Q1 停在公共子表达式 `l_extendedprice * (1 - l_discount)` 的投影上，过滤留在 CPU，字符串键查不到快照字典），并支持 decimal AVG（与 DataFusion 的 `DecimalAverager` 逐位一致）。`tests/tpch_q1.rs` 在 CPU / Metal、1 / 4 分区、三种选项下与 DataFusion 一致，整个查询只有一个 `CubeGroupAggregateExec`。I64 / decimal 的 MIN / MAX 仍未做（Q1 不需要）。

### 4.5 D0–D4 之后的现状

见 [TPC-H 现状与剩余缺口](tpch-status.md)。22 个查询在 SF 0.1 / 1 上都是 L0。只有 Q1、Q6 到了 L2；其余查询的 join 在设备上，但事实表过滤（行片段不能输出 Int64 / Decimal / 字符串）和 join 之上的聚合（I64 / Date32 分组键、穿过 join 的字典）还在 CPU，所以 D2 融合在 TPC-H 上还没有生效。

## 5. 风险

- **计划形状的多样性。** 同一个查询在不同 `target_partitions`、批大小和统计下会出现不同的 Repartition / CoalesceBatches / Projection 插入位置，以及 DataFusion 55 的动态过滤（join 向扫描下推的过滤器）。A1 已把 22 个查询在 1 分区和 4 分区下的实际计划存档（[基线](benchmarks/tpch-baseline.md)），识别器按存档形状写测试。
- **Decimal 结果类型。** 每个算术节点的 precision / scale 都要和 DataFusion 推导一致，否则输出 schema 不同。以 DataFusion 计划里的类型为准，不自己推。
- **值域证明过于保守。** 乘法链的区间会快速放大（Q1 的 `sum_charge` 三层乘法），可能证明不了 I64。退路是 I128 中间值（两个 I64 + mulhi），放在 B2 里先做一次值域筛选再决定。
- **字典编码成本。** o_comment、p_name 这类几乎唯一的列，编码时间和内存接近原列。只对查询实际引用的列编码，并按快照缓存；Q13 是唯一在事实表大字符串列上做 LIKE 的查询，单独测量。
- **内存。** SF 10 的 lineitem 约 6000 万行，所有 Arrow 数据都要在 MemTable 里（行数上界证明的前提），加上设备副本。SF 1 是主要验收规模，SF 10 视机器内存决定。
- **join 顺序和构建端由 DataFusion 决定。** 如果 DataFusion 把非唯一的一侧选作构建端，J1 用不上，只能走 J3。A2 的报告会显示每个 join 的构建端是否唯一，必要时再考虑交换两侧。
- **性能预期。** 在 D2 之前，GPU 只做事实表的过滤和聚合，join 全在 CPU，大部分查询的总时间不会明显下降。L3 主要来自 D2 之后的融合管线。

## 6. 第一步

A1 不依赖任何新能力，而且会立刻暴露适配器在真实查询上的问题（目前测试都是合成表）。建议先做 A1 + A2，以覆盖率表作为之后每个 PR 的基线，然后按 B1 → B2 → C1（Q6）→ B4 → C2（Q1）推进，再进入 join。
