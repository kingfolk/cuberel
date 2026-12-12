# GPU join 调研：hash join 与不等值 join（2026-12-09）

这篇文档回头看 cuberel 的设备 join，对照学术界和工业界的 GPU hash join、不等值 join，列出可以改进的方向和优先级。我们自己的数字都来自 TPC-H SF 1、Apple M1（Metal），见 [G8 join 性能](tpch-g8-join-performance.md) 和 [G8 join 差距](tpch-g8-join-gaps.md)。

## 1. 现在的实现

参见 [D1](tpch-d1-join.md)、[D2](tpch-d2-fused-lookup.md)、[D3](tpch-d3-semi-anti.md)、[D4](tpch-d4-outer-filters.md)、[G7](tpch-g7-partitioned-joins.md)，以及 `src/join.rs`、`src/join_kernel.rs`。

- **哈希表**：非分区的全局表（no-partitioning join）。
  - 线性探测，容量 = next_pow2(2·构建行数)。
  - 槽里只放构建行号，重复键用 `next` 平面串成链。
  - 键在单独的平面里。探测时先读槽，再读行号对应的键平面做比较，是两次相互依赖的随机访问。
- **探测**：
  - 每个探测请求都要在主机上求探测键，然后上传。
  - 唯一表读回每行一个字（`Probe`）。
  - 非唯一表先原子追加 (row, first, count)，再只对多匹配行 `ExpandRows`（#141）。
- **输出**：匹配对读回主机，用 Arrow `take` 拼出 join 输出（`gather=host_take`），下一个设备算子再上传一遍。
  - 只有一个例外：唯一键 inner/semi/anti 下面是分组聚合时，D2 的 `join_lookup=fused` 在设备上 gather，结果不离开设备。
- **join filter**（不等值残余条件）：在主机上对读回的匹配对求值（`filter_pairs`，`filter=host_pairs`）。
- **代价**：唯一表探测的实测代价如下。

| | 小构建表（10K 行） | 大构建表（1.5M 行） |
|---|---|---|
| kernel | 0.58 ns/行 | 2.5 ns/行 |
| 传输 + 解码 | ~1.5 ns/行 | ~1.5 ns/行 |

  另外还有：
  - 每次调用约 250 µs 的固定开销；
  - 一个请求约 350 µs 的同步；
  - 约 1.5 ms 尚未解释的开销。

**结论**：我们的时间主要花在主机边界上（上传、读回、主机 take、再上传、固定开销），kernel 本身是小头。学术界的大部分工作优化的是 kernel 内部（缓存未命中、分区、物化）。这部分对我们有用，但排在后面。

## 2. 学术界：GPU hash join

### 2.1 非分区与分区（radix）join

- **Sioulas 等，ICDE 2019，Hardware-conscious hash-joins on GPUs**
  - 结论：按 GPU 调优的 radix 分区 join，明显快于非分区 hash join。
  - 数据不在 GPU 上时也能到约 10 亿元组/秒，并且能追平或超过最好的 CPU join。
  - 后续工作沿用的分区方式：每个线程块先在 shared memory 里做直方图，再用原子操作预留输出区（bucket chain）。
- **Rui & Tu，SSDBM 2017**：为新架构重写了 GPU 的 radix hash join 和 sort-merge join，比当时最好的 CPU 代码快 5.5× 和 10.5×。
- **Crystal（Shanbhag, Madden, Yu，SIGMOD 2020）**
  - 哈希表：线性探测，每个槽里直接放键和载荷（不用指针），填充率 50%。
  - 代价模型：探测的时间呈台阶状。
    - 哈希表小于某级缓存时，受该级缓存带宽限制。
    - 超出最后一级缓存后，每次探测都是一整条缓存行（GPU 128 B）的 DRAM 读。
    - 实测台阶出现在 GPU L2（6 MB）处。
  - 我们 10K 与 1.5M 构建表的 kernel 差 4.3×，正是这个台阶。
  - 论文明确说：radix join 需要整个输入到齐才能开始，中间结果没法流水线。所以多 join 查询里它们不用 radix join，而是把多个探测融合进一个 kernel。
- **Crystal 的 tile 执行模型**
  - 一个线程块处理一块（tile）事实表行，在寄存器 / shared memory 里依次做选择、多个 join 的探测和聚合，中间结果不写回全局内存。
  - SSB q2.1 的模型是：事实表列只读一遍，小维表常驻 L2，只有大维表（part）的探测会落到 DRAM。
  - 这就是“把多级 join 和聚合融合”的做法。我们的 D2 只融合了最上面一层唯一键 join。

### 2.2 物化（gather）的代价

- **Wu, Koutsoukos, Alonso，SIGMOD 2025，Efficiently Processing Joins and Grouped Aggregations on GPUs**
  - 两个已有的硬件感知 GPU join，在带两列载荷的宽 join 上，物化占总时间高达 75%。窄 join（一列载荷）把这部分藏在找匹配的时间里了。
  - 在 A100 上，非聚簇 gather 比聚簇 gather 慢 8.5×。
  - **GFUR**（gather from untransformed relations）：先只对 (key, tuple id) 做 join，再按 tuple id 去原表取载荷。这就是 late materialization，也是 cuDF 的做法。
  - **GFTR**（gather from transformed relations）：载荷随键一起分区或排序，gather 变成顺序读。
    - 匹配率高于约 20–30% 时，GFTR 胜出：join 最多快 2.3×，分组聚合最多快 2.2×。
    - 匹配率低时，PHJ + GFUR 更好。
  - 分区方式：稳定的 radix 分区（直方图 + 多遍顺序 scatter，每遍 8 bit）。它不受倾斜影响，速度和 bucket chain 相当。
  - 推荐：宽 join、匹配率高、外键倾斜时用 PHJ-TR，否则用 PHJ-UR。
  - 分组聚合：组数不超过 2^14 时，用 shared memory 里按块预聚合的 hash group-by；组数很多时，用基于分区的 group-by。
- **Eiger（arXiv 2607.04489，2026）**
  - 它是单 GPU 的算子库，hash join 和 cuDF 一样用 cuCollections 的 `static_multiset`。
    - 表里只放 tuple id，用用户提供的哈希和比较函数去读真实列。
    - 这样做的原因：任意类型都能用，也不用把键值对塞进 CAS 宽度。
  - 它还有 PHJ 和 SMJ（来自 Wu 等），并按运行时统计（min/max、NDV、匹配率）在实现之间挑选。
  - TPC-H SF 100 在 GH200 上，22 个查询总时间比 cuDF 快 1.8×。
    - Q13、Q17 靠分区 hash join 赢得最多（4.5×、3.1×）。
    - Q21 靠 l_orderkey + l_suppkey 键融合后的排序去重。
  - 执行模型是“完全物化 + 设备上的 late materialization”：每个算子跑完再跑下一个，但所有中间结果都在显存里。

### 2.3 哈希表结构

- **cuCollections（NVIDIA，cuDF 的哈希表）**
  - 开放寻址。
  - 协作探测：一组线程（例如 4 个）用一次合并访存读取相邻的一窗槽，再用 ballot / shuffle 找到匹配。
  - 效果：高填充率下 find 吞吐比一线程一键高 40%，insert 高 13%；低填充率下两者差不多。
  - 重复键（multimap / multiset）沿同一条探测序列存放，所以键重复多时探测序列会变长。
- **cuDF 的 hash join**：构建端把行哈希作为键、行号作为值放进表；探测时对每个候选再做一次逐行相等比较。
- **常见的选择**：
  - 键和行号放在同一个槽里，一次访存既比较又拿到行号。
  - 用较低的填充率（50%）换更短的探测。
  - 维表键连续时，直接寻址（perfect hash）：`slot = key - min`。Crystal 的 SSB 实现就是这样做的。

## 3. 工业界

| 系统 | join 做法 | 输出 | 不等值 |
|---|---|---|---|
| cuDF / RAPIDS | 非分区 hash join（cuco multiset 存行号），sort-merge join | 输出行号对，设备上 gather | `conditional_join`：任意 AST 谓词的嵌套循环；`mixed_join`：等值列走 hash，AST 在设备上对候选对求值；都有先算大小再写的 `*_size` 两遍接口 |
| Eiger | HJ（同 cuDF）+ PHJ + SMJ，运行时挑选 | GFUR / GFTR，全在设备上 | 同 cuDF |
| Sirius（GPU 上的 DuckDB） | 用 libcudf 的 join；支持 hash、nested loop、delim join | 设备上 | nested loop |
| DuckDB（CPU，参照） | 有等值条件就 hash join + 残余 filter；只有一个范围谓词用 piecewise merge join；两个范围谓词用 IEJoin；都没有就 nested loop | — | 见第 4 节 |

这些 GPU 系统和我们最大的不同是：**join 结果从不回到主机**。行号对留在显存里，gather 在设备上做，下一个算子直接读设备列。cuDF 的 `filtered_join` 接口还允许 Bloom filter 预过滤。Gubner 等（DaMoN 2019）测过：Bloom filter 大于 CPU 缓存时，GPU 上的查找比 CPU 快最多 6×。

## 4. 不等值 join

### 4.1 TPC-H 里有哪些

TPC-H 没有纯范围 join（band join、区间重叠）。不等值都以“等值键 + 残余条件”的形式出现：

- **Q21**：`EXISTS (l2: 同 l_orderkey 且 l2.l_suppkey <> l1.l_suppkey)` 和 `NOT EXISTS (l3: 同 l_orderkey 且 l3.l_suppkey <> l1.l_suppkey 且 l3.l_receiptdate > l3.l_commitdate)`。在我们的计划里是带 filter 的 LeftSemi / LeftAnti。
  - 构建端键大量重复，19.4M 行探测。
  - 在 #141 之前，这条路径占 1 分区 Q21 的 225 ms。
- **Q17**：`l_quantity < 0.2 * avg(l_quantity)`，按 partkey 去相关后，变成对聚合结果（partkey 唯一）的 join + 残余比较。
- **Q20**：`ps_availqty > 0.5 * sum(l_quantity)`，同上，构建端按 (partkey, suppkey) 唯一。
- **Q22**：`c_acctbal > (SELECT avg ...)` 的右边只有一行，本质是和常量比较，用不着通用的不等值 join。

### 4.2 已有的算法

- **残余 filter（mixed join）**
  - DuckDB 和 cuDF 都是先按等值键找候选对，再对候选求残余条件。
  - cuDF 的 `mixed_join` 把这一步放在设备上：探测 kernel 里对每个候选对求 AST，只写出通过的对，先算大小再写。
  - 我们做的事一样，但放在主机上：读回全部候选对，`take` 出 filter 用到的列，用 DataFusion 求值。
- **单个范围谓词：piecewise merge join（PWMJ）**
  - 两边按谓词列排序后，匹配是连续的区间。
  - 在 GPU 上做法更自然：构建端排一次序，每个探测行各自二分查找区间端点，得到区间长度，再做前缀和、展开。
  - 这和我们的 count / compact → expand 是同一个三步结构，而且每行互相独立。
  - band join `a.x BETWEEN b.y - c AND b.y + c` 只涉及一列，就是两次二分得到一个区间，很适合 GPU。
- **两个范围谓词：IEJoin（Khayyat 等，VLDB 2015；DuckDB 2022 起使用）**
  - 两边合并后按第一个谓词排序，用置换数组把第二个谓词的顺序映射回来，再用一个位图按序扫描输出。
  - DuckDB 的例子比嵌套循环快 20–100×。
  - 它的核心是一遍有序扫描，带着不断置位的位图，本质上是串行的。DuckDB 也是按排序块对来并行。
  - 我们没有找到 IEJoin 的 GPU 实现。
  - GPU 上常见的替代做法：按选择性更强的谓词排序加二分，得到候选区间，再在区间里过滤第二个谓词。只有第一个谓词足够有选择性时，这样才和输出成正比。
- **嵌套循环**
  - cuDF 的 `conditional_join` 和 Gounaris 等（CCPE 2017）的 GPU theta-join 都是分块嵌套循环：一块构建行放进 shared memory，探测行对它逐个求谓词。
  - 复杂度是 O(M·N)，只适合小输入，或者作为兜底。

### 4.3 半连接 / 反连接上的单个比较：可以降成唯一查表

Q21 这类“同键的另一行满足某个比较”只问存在性，不要求列出匹配对。设集合 S 为同键、过了构建端过滤的构建端非空值：

- 存在 `s <> x` ⟺ S 非空，且 `min(S) <> x 或 max(S) <> x`；
- 存在 `s > x` ⟺ `max(S) > x`，存在 `s < x` ⟺ `min(S) < x`（`>=`、`<=` 同理）；
- x 为 NULL 时比较结果是 NULL，算不存在。S 只统计非空值，所以 NULL 构建值不影响结果。

于是，带一个“构建列 op 探测表达式”残余条件的 LeftSemi / LeftAnti / RightSemi / RightAnti，可以改写成两步：

1. 构建端按 join 键分组，求 min / max。这是设备上的分组聚合，组数等于不同键数，Q21 是 1.5M 个 orderkey。
2. 对这张**唯一**表查表，在探测 kernel 里直接比较。

这样做的收益：

- 链表、compact、expand、读回匹配对、主机求 filter，这些步骤都不再需要；
- 探测从非唯一 join 变成唯一查表，读回只剩每行一个标志，并且可以和 D2 融合。

这个改写是我们根据语义推出来的。上面几个系统都没有提到它。它只适用于存在性语义：只有一个比较，且比较的一边只引用构建端的一列。

**更正（2026-12-10，看过实际计划之后）**：Q21 用不上这个改写。

- Q21 的 EXISTS / NOT EXISTS 在计划里是 LeftSemi / LeftAnti，构建端是 l1（主流水线），探测端才是 l2 / l3（整张 lineitem）。
- 也就是说，“问存在性”的一侧是探测端。要做 min/max，就得先把 600 万行的探测端按 orderkey 分组，代价不比现在小。
- Q17、Q20 的探测端是按键的聚合结果，比较的另一边是表达式，也不适用。
- 对这三个查询，更直接的做法是第 2 项的一个特例：在 Mark kernel 里沿链表对每个 (探测行, 构建行) 对求 filter，通过才标记 visited，匹配对完全不离开设备。见 [G8 设备 join filter](tpch-g8-join-filters.md)。

这个改写留给构建端是“问存在性”一侧的 RightSemi / RightAnti。那时候可以在建表时顺带按链求 min/max，不需要改计划。目前 TPC-H 里没有这种查询。

## 5. 对照与建议

按预期收益和代价排序。“依据”一栏写的是对应的实测或文献。

| # | 方向 | 解决什么 | 依据 | 工作量 |
|---|---|---|---|---|
| 1 | **join 结果留在设备上**：探测输出行号对（或唯一表的行号平面）留在显存，设备上 gather 成 `DeviceBatch`，交给下一个 join / 过滤 / 聚合。D2 的融合推广到非唯一表和多级 join 链，相当于 Crystal 的多 join 融合、cuDF / Eiger 的设备上 late materialization | 读回匹配对、主机 `take`、下一个算子再上传，以及每层 join 的固定开销 | 传输 + 解码 ~1.5 ns/行，是小表 kernel 的 2.6×；每次调用 ~250 µs + 1.5 ms 固定；Wu 等测到物化最多占 75%，而我们的物化还跨了主机边界 | 大（要定义设备上的 join 输出、可变长输出的上界或两遍计数、与选择链对接） |
| 2 | **残余 filter 在设备上求值（mixed join）**：用已有的表达式编译器把 join filter 编进 `Compact` / `ExpandRows` / 唯一探测 kernel，只输出通过的对或标志 | Q17、Q20、Q21 的 `filter=host_pairs`：读回全部候选对，再在主机上 take 和求值 | cuDF `mixed_join` 的做法；Q21 的匹配率本来就只有 6–11%，filter 后更少 | 中 |
| 3 | **半连接 / 反连接上单个比较的 min/max 改写**（4.3 节） | 构建端“问存在性”的 RightSemi / RightAnti 变成唯一查表 | 原先以为适用于 Q21，看过计划后不适用（见 4.3 节的更正）；Q21 改由第 2 项的设备 Mark filter 解决 | 中；TPC-H 暂无用例 |
| 4 | **直接寻址表**：构建时看键的 min/max，`max - min` 不超过约 4 × 行数时，用 `slot = key - min` 的数组代替哈希表，唯一键直接放行号，重复键仍串 `next` | 免去哈希、探测序列和键比较，一次访存 | Crystal 对 SSB 维表就这么做；TPC-H 的 partkey、suppkey、custkey、nationkey 是连续的，orderkey 在 SF 1 上是 1.5M 行占 6M 的值域 | 小 |
| 5 | **键放进槽里**：哈希表槽存 (键或键的指纹, 行号)，比较时不再走 slot → row → 键平面的依赖访问；可再加 SIMD-group 协作探测（cuco） | 大构建表的 kernel（2.5 ns/行） | Crystal 和 cuco 的槽都是键 + 值；大表时少一次随机缓存行读 | 小到中 |
| 6 | **选择性唯一探测压缩**：唯一探测也走原子追加，只读回匹配行 | Q21 的唯一探测读回每行一个字（1 分区 50 ms） | 已在 G8 差距里列出 | 小 |
| 7 | **零拷贝统一内存**：上传直接把页对齐的 Arrow 缓冲包成 Metal buffer（`newBufferWithBytesNoCopy`），读回直接读 shared 存储 | 所有算子的上传和读回拷贝，不只是 join | M1 是统一内存，CPU 和 GPU 读同一块物理内存；需要页对齐分配器，并改 CubeCL | 中到大（CubeCL） |
| 8 | **按代价放置**：按构建行数、估计的探测行数、匹配率、分区数，选择 CPU 还是设备 join（Eiger 的运行时挑选） | Q2、Q11 这种全是小 join 的查询设备上更慢；4 分区下 CPU join 整体更快 | G8 的 `--cpu-joins` A/B 对比 | 中 |
| 9 | **radix 分区 join / GFTR** | 构建表远大于末级缓存时的 kernel | Sioulas、Wu、Eiger：构建表超过 L2 时 PHJ 胜出；但 Crystal 指出它不能流水线 | 大；SF 1 上 kernel 不是瓶颈，到 SF 10 以上再看 |
| 10 | **一般的不等值 join**：单个范围谓词或 band join 用“构建端排序 + 每行二分 + 计数 / 展开”；两个范围谓词先按一个谓词取区间再过滤；最后兜底用分块嵌套循环 | TPC-H 用不到，通用 SQL 需要 | DuckDB 的 PWMJ / IEJoin，cuDF 的 conditional join | 中到大 |

### 建议的顺序

1. **先做 3 + 2**（已做，见 [G8 设备 join filter](tpch-g8-join-filters.md)）：
   - 看过计划后，3 不适用于 Q21（见 4.3 节的更正）。
   - 2 先落在 LeftSemi / LeftAnti 的 Mark kernel 上，Q21 的两个 join 因此不再读回匹配对。
   - Q17、Q20 的 filter 用到 38 位 decimal 和 Float64，超出设备类型，仍在主机上求值。
2. **再做 4、5、6**：都是 kernel 层的小改动，可以一批做完。它们对 kernel 时间有效，但端到端的收益受限于第 1 项还没解决的主机边界。
3. **然后做 1**：这是根本性的改动，也是 GPU 系统和我们最大的差距。它和 D2 融合、选择链、分区流的关系需要先设计，建议单独出一份设计文档。
4. **7 和 8** 和 join 本身相对独立，按需安排。**9 和 10** 等到有更大规模或非 TPC-H 的需求时再做。

## 参考

- Sioulas, Chrysogelos, Karpathiotakis, Appuswamy, Ailamaki. Hardware-conscious Hash-Joins on GPUs. ICDE 2019. https://infoscience.epfl.ch/record/262530
- Rui, Tu. Fast Equi-Join Algorithms on GPUs: Design and Implementation. SSDBM 2017. https://cse.usf.edu/~tuy/pub/SSDBM17.pdf
- Shanbhag, Madden, Yu. A Study of the Fundamental Performance Characteristics of GPUs and CPUs for Database Analytics (Crystal). SIGMOD 2020. https://arxiv.org/abs/2003.01178
- Wu, Koutsoukos, Alonso. Efficiently Processing Joins and Grouped Aggregations on GPUs. SIGMOD 2025. https://arxiv.org/abs/2312.00720
- Eiger: An Efficient Library for GPU-based Data Analytics. 2026. https://arxiv.org/abs/2607.04489
- NVIDIA. Maximizing Performance with Massively Parallel Hash Maps on GPUs (cuCollections). https://developer.nvidia.com/blog/maximizing-performance-with-massively-parallel-hash-maps-on-gpus/
- libcudf mixed / conditional join API. https://docs.rapids.ai/api/libcudf/stable/mixed__join_8hpp_source 、https://docs.rapids.ai/api/libcudf/stable/conditional__join_8hpp_source
- Sirius. https://github.com/sirius-db/sirius 、https://arxiv.org/abs/2508.04701
- Khayyat et al. Lightning Fast and Space Efficient Inequality Joins. PVLDB 8(13), 2015.
- DuckDB. Range Joins in DuckDB. https://duckdb.org/2022/05/27/iejoin.html
- Gounaris et al. GPU processing of theta-joins. CCPE 2017. https://datalab-old.csd.auth.gr/~gounaris/2017CCPE.pdf
- Gubner, Tomé, Lang, Boncz. Fluid Co-processing: GPU Bloom-filters for CPU Joins. DaMoN 2019.
