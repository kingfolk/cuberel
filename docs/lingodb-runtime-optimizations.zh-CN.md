# LingoDB 小优化对 Cuberel 的借鉴评估

调研日期：2026-12-09。LingoDB 固定为 `640ba16eb87fb839c2a52cf454cdead866637934`，Cuberel 对照 `/Users/devilhill/Codes/cuberel` 的 `2bd204e7dcf04cca03bcf4119d9389759dc36ae9`。本报告基于源码检查和已有项目报告；没有运行新的性能实验，下面的收益判断均为待验证假设。

## 结论与优先级

LingoDB 值得借鉴的共同点是：把字符串内容访问、内存分配、键比较、物化和重新建表推迟到确实需要时。Cuberel 已具备字典编码、Arrow Utf8View、批量上传、compact validity、融合和局部预聚合，不宜重复实现这些基础机制。

| 顺序 | 候选改动 | 当前缺口 | 改动规模 | 推荐理由 |
|---|---|---|---|---|
| 1 | 字典谓词自适应选择区间或位图 | 超过 16 个 code 区间时拒绝放置 | 小至中 | 保留当前 DataFusion 字符串语义求值，设备只新增查表；适合先做独立实验 |
| 2 | join build 保留分块 payload，先只拼接必要键 | 当前对 build 的整批所有列做 concat | 中至大 | 现有 G8 归因明确记录大 build 的拼接成本；优先解决拷贝而非更换 allocator |
| 3 | 按提交完成边界管理的 scratch workspace | join、group 等仍有多个独立临时 plane | 中 | 可扩展现有 `allocate_grouped`；先批量分配，再考虑复用 |
| 4 | 原生字符串访问复用 Arrow Utf8View | 高基数字符串通常无法走字典设备路径 | 大 | 16 字节 view、短串内联、前缀过滤适合 GPU；不是立即替换 I32 字典 |
| 5 | join probe 增加 hash/tag 预过滤 | 非空槽总要读取 build key 做精确比较 | 中 | 多列键、宽键、低命中率时可能省随机访问；单 I32 键未必受益 |
| 6 | 扩展局部预聚合与哈希状态复用 | 已有局部表和自适应策略，仍存在状态物化边界 | 大 | 借鉴有价值，但要先证明当前局部表或建表是瓶颈 |

这里的顺序兼顾实施成本和证据强度；如果目标只看 TPC-H 端到端耗时，先检查第 2 项的受影响 join。

## 1. 字符串：16 字节表示的价值与适用范围

源码：[VarLen32](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/helpers.h#L82)、[比较 lowering](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Conversion/UtilToLLVM/LowerToLLVM.cpp#L320)、[短串哈希](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Conversion/UtilToLLVM/LowerToLLVM.cpp#L372)。

`VarLen32` 的名称中的 32 对应长度字段宽度；它的值表示占 16 字节：

```text
短串，长度 <= 12 字节：
  [ length: u32 ][ inline bytes: 12，尾部归零 ]

长串，长度 > 12 字节：
  [ length: u32 ][ prefix: 4 bytes ][ encoded pointer: 8 bytes ]
```

三个配套优化比“小字符串优化”这个名字更值得学：

1. **先比较 length + prefix。** 等值比较先用前 64 bit 同时检查长度和前四字节；不匹配即可拒绝，避免访问长串内容。长度与前缀都匹配的长串仍要精确比较内容。
2. **短串比较和哈希不追指针。** 已规范化的短串可以直接比较完整表示；短串哈希组合两个 64 bit word。编译器发现等值比较的一侧是短字符串常量时，直接生成整个表示的相等比较。
3. **常见路径与复杂路径分开 lowering。** 字符串比较并非一律调用通用 runtime 函数；但该版本的 `!=` 和有序比较仍调用 runtime，不能概括成“全部字符串比较都只比较整数”。

`length` 是 UTF-8 **字节数**，不是 SQL 字符数。长度不等可以拒绝等值，不能用来直接决定字典序。两个长串的指针不同也不表示内容不同。

### 在 Cuberel 中怎样用

项目已接受 `Utf8`、`LargeUtf8`、`Utf8View`，并把可利用的快照字符串列编码为 I32；见 [dictionary.rs](../src/datafusion/dictionary.rs)、[G3 字符串过滤](tpch-g3-string-filters.md)。低基数列继续保留这个路径：每行 code 为 4 字节，比每行 16 字节 view 更小，设备也无须读取原文。

Arrow 的 [Variable-size Binary View](https://arrow.apache.org/docs/format/Columnar.html#variable-size-binary-view-layout) 已有相同的短串阈值与前缀设计；长串尾部使用 buffer index + offset，较 CPU 指针更适合跨设备。建议未来直接在这套格式上设计受限的设备字符串访问：

```text
低基数、快照可复用： I32 dictionary codes
高基数、确需字符串比较： Utf8View descriptors + 必需的 data buffers
无足够设备工作：       维持 DataFusion CPU 路径
```

首个原生字符串实验只实现等值过滤和短串常量比较。先读取 descriptor，长度/前缀不匹配就结束；长串精确比较才读 payload。`Utf8` 转 view 的构建和上传成本必须计入，不能为了短查询每次重编码整个列。GPU 上可用四个 U32 word 表达，不要求 CubeCL/Metal 支持原生 I128。

### 不宜照搬的细节

- LingoDB 指针编码含 storage class，不是可直接上传的地址。该版本还有 `GLOBAL`、`TRANSIENT`、`REFCOUNTED`，默认构建开启引用计数；“所有字符串都只有 arena、没有引用计数”不成立。
- `promoteToGlobal` 对 transient 长串分支仍有 TODO；它不是可直接复制的完整跨生命周期证明。
- `read8PadZero` 的非 ASAN 分支包含按地址条件向逻辑范围外读取再屏蔽的实现。Rust slice/设备 buffer 必须遵守真实边界，不能直接搬这种读法；短串尾部应使用有界 load 或有明确分配保证的 padding。
- LingoDB 的无效字符串 sentinel 不应替换 Cuberel 已有 NULL bitmap。空串、NULL、字节顺序、缓冲区所有权仍按项目现有契约处理。

## 2. 最先可做的字符串优化：字典谓词查表

这是从 LingoDB“根据已知输入形状生成便宜执行路径”引出的 Cuberel 方案，**不是声称 LingoDB 已有同一个字典位图实现**。

当前 [Dictionary::evaluate](../src/datafusion/dictionary.rs) 已让 DataFusion 在每个 distinct value 和一个 NULL 上执行谓词，再把匹配码变成区间。`MAX_CODE_RANGES = 16`；超过上限时拒绝设备放置。G3 记录了后缀/中缀 LIKE 的这个缺口。

增加一个表示选择：少量连续匹配继续用区间；分散匹配改为一张 code 位图：

```text
keep(code) = (words[code >> 5] >> (code & 31)) & 1
```

字典 D 个值需 `4 * ceil(D / 32)` 字节，D=1,000,000 时约 122 KiB；现有 2^24 个值上限对应 2 MiB/谓词。构建仍是 O(D)，对每行的设备测试为一次查表和位操作。是否划算取决于字典大小、查询复用、选择率和上传开销。

实施边界：

- 保留 NULL 输入的独立结果；不能把三值逻辑压成普通 true/false。第一版可沿用“非 NULL 字典值若算出 NULL 就拒绝”的边界，之后再考虑 value/validity 两张位图。
- code 必须来自同一个已固定字典；NULL 行不得用无效码越界索引。
- 新增查表表达式/只读 binding、ABI 与 kernel identity 的形状标识；位图内容作为运行时数据绑定。不能命中一个旧 kernel/plan cache 后错误使用另一个谓词的位图。
- 位图构建、上传、复用和保留都要计入资源与成本。扩大放置范围不等于获得加速。

另一个后续候选是 `code -> derived code`：在字典上一次求值 `SUBSTRING` 等不可变表达式，设备按原 code gather 新码。这能补当前字符串表达式分组键的缺口，但比 Boolean 位图多出结果字典、NULL 映射和分组输出契约，建议拆开。

## 3. 分配：借鉴 arena 的生命周期，先减少调用与拷贝

源码：[Arena / ExecutionContext](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/ExecutionContext.h#L23)、[状态释放](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/runtime/ExecutionContext.cpp)。

LingoDB 的字符串 arena 按 scheduler worker 分开：小于 16 KiB 的请求从 1 MiB chunk 中推进指针；至少 16 KiB 的请求直接分配；chunk 与独立大块记录到列表，在 arena 析构时统一 free。小块路径不逐对象 free，也不需要各 worker 争抢同一把分配锁。

这是一条**特定字符串分配路径**。`allocStateRaw` 仍用 malloc 并登记释放，GrowingBuffer 自己也分配块；不能把整个系统说成单一通用 arena。1 MiB / 16 KiB 是实现参数，不是 Cuberel 的最优参数。这个 arena 按字节推进，也不能直接当作任意类型的对齐分配器。

还有独立的一层：顶层 [CMakeLists](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/CMakeLists.txt#L55) 默认开启 `ENABLE_MIMALLOC`，[工具构建](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/tools/CMakeLists.txt) 链接 `mimalloc-static` 并设置 override 宏。这与 arena 的减少分配次数是两回事。Cuberel 可在独立 benchmark 可执行程序中比较系统 allocator 与 mimalloc 的 host 成本，但不宜由库替应用设置全局 allocator；它也不能替代 CubeCL 的设备内存管理。只有 host 分配占比明确时，才值得安排这个实验。

### 当前已有基础

- [input_bytes.rs](../src/input_bytes.rs)：预留最终容量，利用 u128 backing 满足 Bytes 对齐，避免中间 byte Vec 和扩容。
- [upload.rs](../src/upload.rs)：Batched 输入使用对齐后的共享 backing；throughput preset 已选择 Batched 和 Compact validity。
- [resident.rs](../src/resident.rs)：`allocate_grouped` 已通过一次 `empty_tensors` 请求多个对齐 plane，[整数聚合](../src/aggregate/integer.rs)已经使用。
- [backing.rs](../src/backing.rs)、[所有权契约](input-backing-ownership.md)：区分 allocation 身份与 range/view 身份。
- [SharedResources](../src/datafusion/resources.rs)：已有请求、stream 和输出所有者持有的预算 reservation。

因此先把固定大小的 join/group 临时 plane 纳入统一布局/批量分配，再评估跨请求 scratch 复用。不要先写一个取代 CubeCL 的通用设备 allocator。

GPU workspace 的所有权应绑定**请求或 stream 的完成批次**，不能简单绑定当前 OS 线程：async 任务会迁移，也可能有多个提交尚未完成。一次 kernel launch 返回不表示可以 reset arena。完成、取消 drain、失败 poison、外部结果存活、保留的 overflow/error witness 都需要维持原有约束。

若之后做复用：静态布局先按对齐分配；只有可证明没有并发使用、没有外部读者、完成且错误检查已结束的内部区间才可覆盖。不能因为两个 view 共用 allocation 就放宽现有输出 alias 检查。预算应计真实保留 backing 与 padding，不能只报活跃切片大小。

历史 [runtime attribution](benchmarks/sql-runtime-attribution.md) 在其限定的 warm fixture 中发现原生 MTLBuffer 新分配通常为 0；该报告不是当前版本的新测量，但足以反对未经归因就认定“malloc 是主要瓶颈”。逻辑 allocation 计数、runtime pool 操作和真实 native allocation 要分开看。

## 4. 分段增长与延迟建索引：先避免整表拼接

源码：[FlexibleBuffer](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/Buffer.h#L43)、[GrowingBuffer](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/runtime/GrowingBuffer.cpp)、[HashIndexedView::build](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/runtime/LazyJoinHashtable.cpp#L12)。

`FlexibleBuffer` 满了就添加一个更大块，旧元素不搬家；merge 转移块描述符，不复制已有 payload。增长系数是 1.2。`HashIndexedView` 在记录数量已知后，为现有块中的 entry 建桶索引，不先把所有记录整理成一个连续数组。entry 内保存 hash，避免建索引时重新计算完整 key hash。

它不是完全没有复制：`asContinuous` 会物化并复制，排序也可能生成连续结果。应借鉴的是“连续内存成为必要条件时才付拷贝成本”，而非增长系数。

当前 [collect_build](../src/datafusion/join.rs) 收齐 build batch 后，调用 `concat_batches` 拼接所有列，再 compact view、构建设备键表。已有 [G8 报告](tpch-g8-join-performance.md) 记录 Q18 大 build 的 concat 为 42–46 ms；这是旧实验的局部归因，不是本次测得，也不能把它全算成可消除收益。

建议分两步：

1. **保留 payload batches，只拼必要键。** GPU 仍使用连续 key plane 与全局 row id；host 保存 batch 起始行号，把匹配 id 映射为 `(batch, local_row)` 后分批 take，恢复原输出位置。这能先减少宽字符串和未参与键计算的列的拼接。
2. **必要时再让键也分块。** 上传/构建按 batch 追加，索引指向稳定的 batch/row 或有界全局 id。要处理 binding 数上限、重复键链、分区、外连接 visited 状态和资源释放；不宜与第一步一次完成。

分块输出可能增加分派和 gather 次数；低选择率、宽 payload 更有希望受益，高命中率窄表未必。分别观察 host copied bytes、保留 bytes、concat/gather 时间和端到端耗时。

## 5. hash/tag：先过滤再追 key，不能照搬指针位技巧

源码：[tag / matchesTag / filterTagged](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/helpers.h#L326)。

LingoDB 在桶头的 tagged pointer 中保存一个 16 bit、会累积的 Bloom mask；lookup 用 hash 导出的 mask 测试，不可能匹配就不追链。它是桶内集合的近似过滤器，**不只是每条 entry 的精确 hash 指纹**；可能有假阳性，仍要精确比较。

Cuberel 的 [find_head](../src/join_kernel.rs) 在遇到每个非空槽时，读取 build key 的各个 word 做比较。可试一个较小的 hash tag/control plane，先排除大部分不匹配槽。GPU 应使用显式整数元数据，不能压缩 CPU 指针高位；保留全部 row-id 范围。

这和 LingoDB 的桶 Bloom 实现是两种设计。第一版可以只在 build 全部完成、表对 probe 只读后生成/使用槽 tag，保留现有 build 原子协议；或者对 build row 预先算好不可变 tag。无论哪种，都须证明 tag 与槽对应、哈希一致且没有假阴性。不能把 tag 和 row id 分别写入后就假设发布顺序安全。

适合多列/宽键、低命中率、较高碰撞的独立实验。单 I32 键可能多读一个元数据 plane 反而更慢。Cuberel G8 已经把重复键改为一槽加链，避免此前重复键导致的长探测簇；不应重新建议这项已经完成的修复。

## 6. 预聚合：小 cache 可以只做压缩，不必承担最终分组正确性

源码：[PreAggregationHashtableFragment](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/PreAggregationHashtable.h)、[insert / 分区 merge](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/runtime/PreAggregationHashtable.cpp)、[lowering](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Conversion/SubOpToControlFlow/SubOpToControlFlow.cpp#L3090)。

worker fragment 的前端是 1024 槽的直接映射 cache。命中完整 hash 和 key 才复用聚合状态；不命中就追加一条 partial，并覆盖 cache 指针。旧 partial 保留在 64 个按 hash 分区的输出 buffer 中，最终按分区精确合并。因此 cache 碰撞只降低预聚合效果，不会丢失旧组。

这种设计把“重复项压缩”和“完整分组”分开，可避免前端 cache 为追求完整容纳所有组而增长、重哈希。

Cuberel 已有 [local_plan / adapt_local_plan](../src/group.rs)、shared-memory 局部预聚合、全局 atomic 表和 fused accumulation。后续可比较：短定长 cache + 正确 spill/merge 是否比当前局部开放寻址更适合较高基数。不要照搬 CPU 的 1024 槽和 64 分区；GPU shared memory、原子争用、spill bytes 和 occupancy 都不同。

仅允许可合法合并的聚合。I32 checked error、精确宽 SUM 及当前 F32 归约顺序契约必须保持，不能把浮点加法当作任意结合的运算。

## 7. 编译期小优化：少一次通用处理、物化或建表

### 常量形状专门化

[OptimizeRuntimeFunctions](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Dialect/DB/Transforms/OptimizeRuntimeFunctions.cpp) 把固定单位的 EXTRACT/DateDiff 改写成具体函数，并把满足限制的常量 LIKE 模式送往 ConstLike。[constLikeImpl](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Dialect/DB/RuntimeFunctions/RuntimeFunctions.cpp#L87) 可把简单 `abc%` 改成 startsWith，也可拆成确定的搜索片段。

Cuberel 的低基数字典路径已经把这类逐行字符串工作提升到 distinct values 上。优先保留这个优势；将来原生字符串路径只对已验证的常量模式专门化。LIKE escape、`_` 的字符语义、NULL 与 DataFusion 一致后才可放置。

### 延迟 gather 和消除物化

[PullGatherUpPass](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Dialect/SubOperator/Transforms/PullGatherUpPass.cpp) 根据下游列使用把 gather 拆分到需要的位置；[ReuseLocalPass](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/src/compiler/Dialect/SubOperator/Transforms/ReuseLocalPass.cpp) 包含消除 materialize/scan、数组物化和重建 hash table 的规则。

Cuberel 已有 resident input、DeviceSelection、selected projection、融合 aggregate 和 fused lookup；值得继续的是把 row id / code 在兼容的相邻设备阶段之间保留下来，只在 Arrow 输出/CPU 消费者边界取回 payload。全阶段强制晚物化也可能增加随机访问，所以要由投影宽度、选择率、消费者类型决定。

`ReuseHashtable` 的具体启发是：若已有聚合 map 的相同键能满足下一段 lookup，就不必先输出再重建索引。Cuberel 的 group table 与 join table 物理布局和 NULL/重复键语义不同；这是中期 IR/状态视图设计，不是把两个 Handle 直接互换的小补丁。

### 带适用边界的紧凑选择向量

LingoDB [BatchView](https://github.com/lingo-db/lingo-db/blob/640ba16eb87fb839c2a52cf454cdead866637934/include/lingodb/runtime/ArrowView.h) 声明最多 65536 行、U16 selection vector 和预生成 identity vector。它提示“批内行号”可以比全局行号窄，但这里只确认该接口，未将它作为全部执行路径都在使用的性能结论。

Cuberel 的 throughput 请求可为 2^18 行，U16 装不下。只有 future tile 内局部位置适合压缩；跨 tile 输出仍需 base + U32 row id。当前不建议为了省索引带宽缩小所有请求，固定 launch/提交成本可能更高。

## 8. 附带发现：缓存上限与文档需区分

- `DictionaryCache` 以 64 entries 限制缓存，字典还固定原数组并保存逐行 codes；entry 上限不是 byte 上限。可增加独立的字节预算/LRU 统计，按底层 allocation 去重，避免多个 view 重复计数。移出缓存也不代表正在执行的计划已放弃其 Arc。它是资源可预测性改进，不能直接当作提速方案。
- `DictionaryCache::get` 在持有全局 entries Mutex 时构建新字典；多查询同时遇到不同新列时可能串行。若冷规划并发证据需要，可改为短锁查找 + 按 key single-flight 构建。不能简单解锁后任意重复建表，造成内存峰值和浪费。优先级低于明确的执行热点。
- [sql-strings.md](sql-strings.md) 仍描述“CubeExec 不读字符串”和 by-value 编码二分查找；当前 G3 已支持字符串行过滤，`Dictionary::code` 已用惰性构建的哈希索引。能力判断应以当前源码和 G3 文档为准。本报告未顺带修改历史说明。

## 9. 后续验证范围

本轮是源码调研与文档，不新增 benchmark、不重跑完整矩阵；符合 AGENTS.md 的分析任务规则。落地时每次只验证一项机制，先验证语义和资源约束，再判断速度。

| 候选 | 最小正确性覆盖 | 机制指标 | 性能范围 |
|---|---|---|---|
| 字典谓词位图 | >16 离散区间、NULL/空串、code 边界、切片、字典缓存重用；逐行对照 DataFusion | range/bitmap 选择、查表字节、构建/上传与 cache reuse | 受影响 LIKE/IN workload，保留原少区间控制；CPU 对照用于端到端判断 |
| 分块 join payload | 一/多 batch、跨边界 id、重复键、semi/anti/outer/mark、输出位置、取消与预算 | concat/copied bytes、retained bytes、gather 次数 | G8 中大 build 的对应 join，加一个小窄表控制 |
| workspace | padding、超预算预拒绝、并发、失败 drain、延迟 error、外部结果存活 | 逻辑请求 vs native allocation、runtime lock/queue、峰值保留 | 若只影响通用 aggregate，按 AGENTS 默认 8M/256K Windowed fixture；否则限定受影响路径 |
| Utf8View 等值 | 长度 0/4/8/12/13、UTF-8、多 buffer、相同前缀不同尾部、相同内容不同 offset、NULL | payload 实际读取比例、编码/上传、分支开销 | 高/低基数及短/长串配对；包括既有字典路径和 CPU |
| hash/tag | 强制 hash/tag 碰撞、全不命中、多列与重复键、NULL | probe 次数、key word 读取、tag 假阳性、额外字节 | 宽键低命中与单 I32 高命中控制 |

实验前明确 cases、进程/样本预算和 parent/candidate；使用匹配的 release、profiling Off 样本、轮换 A/B、保留不利结果。GPU 路径必须验证 native Metal；CPU 后端代替不了设备同步/原子正确性。没有实测前，不预报倍数收益。


## 六层实施记录（2026-12-10）

上文为初始源码调研快照；后续实现和实测分别记录在以下 stacked draft PR 中。按表中顺序 review/合并，每层 base 均为上一层分支，第一层 base 为 main。

| 层 | 实现 | PR | 作用范围与记录 |
|---|---|---|---|
| 1 | 字典区间/位图自适应 | [#143](https://github.com/kingfolk/cuberel/pull/143) | [SQL/表达式 ABI、预算与验证](lingodb-01-dictionary-bitmaps.md) |
| 2 | 分段 join payload、按需 gather | [#145](https://github.com/kingfolk/cuberel/pull/145) | [分段保留、allocation 级 reservation 与完整测量](lingodb-02-segmented-join.md) |
| 3 | 对齐 scratch backing 与完成边界 | [#147](https://github.com/kingfolk/cuberel/pull/147) | [group/join 分配、padding 和 grow 峰值预算](lingodb-03-grouped-scratch.md) |
| 4 | 原生 Utf8View 常量等值比较 | [#148](https://github.com/kingfolk/cuberel/pull/148) | [可复用设备列的受限显式 API；未自动扩大 SQL 放置](lingodb-04-native-utf8view.md) |
| 5 | 宽键 join full-hash 预过滤 | [#149](https://github.com/kingfolk/cuberel/pull/149) | [精确碰撞回退、预算及宽键/I32 控制测量](lingodb-05-join-hash-prefilter.md) |
| 6 | 受限局部预聚合与分片状态复用 | [#150](https://github.com/kingfolk/cuberel/pull/150) | [显式 policy 和设备 fragment merge；默认 SQL 策略保持原样](lingodb-06-group-state-reuse.md) |

每层均有 native CPU/Metal 正确性检查及相关预算/生命周期验证。第1、2、5层保留固定样本及不利结果；第3、4、6层以接口、计数和语义验证限定结论，没有未经测量的端到端提速承诺。尤其第2层 Q12 控制组退化、第5层 I32 p95 上升均保留在各自证据中。第4层暂不包括通用字符串表达式/LIKE/排序或 SQL 自动放置；第6层暂不包括通用 group-state join 索引和自动 SQL 分片状态复用。

2026-12-10补充：[六层最终版本的TPC-H Q1/Q18/Q12检查](benchmarks/lingodb-stack-tpch-2026-12-10/README.md)完成198个固定样本。Q1 warm基本持平；Q18、Q12 pooled warm中位数本轮分别慢约6.9%、8.0%。当前证据不支持宣称TPC-H整体提速，且不能从完整stack对照单独归因到某层。
