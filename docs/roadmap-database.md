# Cuberel 路线图：从查询加速器到嵌入式分析数据库

2026-12-19。本文讲性能以外的工作。性能主线仍是 [roadmap-2026-12.md](experiments/roadmap-2026-12.md)，两条线可以并行。

## 1. 结论

Cuberel 现在是 DataFusion 上的一个查询加速器，输入是内存表。它要成为数据库，最缺的是三件事：能直接读文件、内存不够时也能跑完、别人能方便地用起来。

**定位：** 用 Rust 写的嵌入式分析引擎，直接查询 Parquet，在 Apple 芯片上能用 GPU。不逐项追 DuckDB 的功能。

|阶段|内容|规模|依赖|
|---|---|---|---|
|0 正确性护栏（完成）|全量 CI、差分测试、许可证|小|无|
|1 Parquet|先能载入，再能直接扫描，并保住现有优化|大|0 的差分测试|
|2 内存与并发（完成）|统一内存上限、排队、落盘|大|1 的直接扫描|
|3 可用入口|连接 API、命令行、Python|中|1 的载入即可开始|
|4 持久化|建表、追加、原子提交|中到大|1、3；开工前要先做一次决策|
|5 类型与发布|按 ClickBench 的结果补设备类型，发布 crate|中|1 的 ClickBench|

阶段 0 和阶段 1 的第 1 步可以立刻同时开始。

## 2. 现状与依据

以下来自 2026-12-19 的 main（`bebf9d3`），读代码和依赖配置得出，没有为本文另跑测试。

### 2.1 数据只能从内存进来

- `Cargo.toml` 关掉了 DataFusion 的默认特性，没有打开 `parquet`、`compression`、`nested_expressions`、`crypto_expressions` 和 `recursive_protection`。CSV、JSON 和 Arrow 文件可以走 DataFusion 自带的读取，但仓库里没有测试。
- 字符串、数学、正则函数没有显式打开，目前是被依赖的默认特性带进来的。应当显式声明，免得升级依赖时悄悄消失。
- 优化依赖内存表。`src/datafusion` 下有 17 个文件直接引用 `MemorySourceConfig`（含测试代码）。换成文件扫描后，会受影响的主要有：

|机制|位置|换成文件后|
|---|---|---|
|列值域证明|`lineage::column_range`|得不到值域；需要它的 Int64、Decimal128 运算留在 CPU（`range_unproven`）|
|唯一性证明|`lineage::unique`|一律视为未证明，影响融合查找、join 输出上界和行数估计|
|行数上界与采样|`global::row_bound`、`estimate`|采样失效，代价模型失去依据|
|输入缓存|`global::snapshot`|不缓存，每次查询重新上传|
|结果缓存、共享子计划|`result_cache`、`shared`|不命中，因为键是 Arrow 数组的地址|
|字典编码|`dictionary::snapshot_arrays`|字符串分组和谓词失去字典路径|

所以只打开 `parquet` 特性，Parquet 能查了，但大多会退回普通 DataFusion 的速度。

### 2.2 资源不足时会失败

- 共享资源默认上限是设备 256 MiB、主机 512 MiB。字节数或请求数超限时立即返回 `SharedResourceError`，不等待，也不退回 CPU（[sql-lifecycle.md](design/sql-lifecycle.md)）。
- 规划期预算只管单个计划。多个查询并发时仍可能失败，这是[阶段 0 明确保留的边界](experiments/roadmap-2026-12.md#阶段-0-实施记录2026-12-16)。
- 内存上限分散在好几处：DataFusion 内存池、`SharedLimits`，以及输入、build、结果三个缓存各自的容量。没有一个总数。
- `RadixAggregateExec` 不能落盘，内存可能不够时改用 DataFusion 的聚合。DataFusion 55.2 的聚合、排序和 sort-merge join 能落盘，但 hash join 不能。
- 设了内存上限，性能会先降一截：内存池有限时，直接寻址的 join 会整个关闭，radix 聚合在预计放不下时也会改走 DataFusion。

### 2.3 测试没有守住主干

- CI 只跑 `sql_matrix` 的 48 个用例，而且只在 CubeCL CPU 上。仓库约有 476 个测试函数（按参数展开后更多），包括 22 题 TPC-H 的结果对照，都只在本地跑。
- 没有随机差分测试，也没有 sqllogictest。
- 近期的优化（key mask、magic set、共享子计划、按过滤后的输入建 join）都会改写计划。这类错误通常不报错，只是结果不对。

### 2.4 别人用不起来

- 没有命令行、Python 包或简单的连接 API。使用者要自己拼 `SessionStateBuilder`，`AdapterOptions` 有 35 个调节选项。
- GitHub 仓库是公开的，`Cargo.toml` 写着 `MIT OR Apache-2.0`，但没有许可证文件。
- `publish = false`，并且依赖 CubeCL fork 的 git 版本，所以不能发布到 crates.io。
- README 里的 CubeCL 版本（`5037c06`）已经过期，实际固定在 `60096bc`。
- **CPU 侧的改写也要有设备执行器才生效。** magic set、key mask、收集 build、直接寻址和 radix 聚合的开关都存在 `Engine` 里，`planning_only()` 没有 `Engine`，所以这些改写全部跳过。没有 GPU 的机器只能带上 CubeCL CPU 运行时和 LLVM，否则就是原样的 DataFusion。而 SF10 上约 2.4 倍的提升正是来自这些 CPU 侧的工作（[对比报告](experiments/tpch-compare-2026-12-19.md)）。

### 2.5 没有持久化

表随进程消失。内存表的 INSERT 由 DataFusion 提供，没有事务、WAL 或崩溃恢复。

## 3. 阶段

每个 PR 沿用现有做法：写明问题、验收方式和测量结果。下面的数字目标是初始值，拿到第一次基线后再定。

### 阶段 0：正确性护栏

1. **CI 跑全部测试。** 在 Ubuntu 上跑 CubeCL CPU 的全量测试，以及 `fmt`、`clippy` 和无运行时的编译检查。现在单个用例集的任务要 10–15 分钟，大部分可能是编译，先测清再决定缓存和拆分。
2. **Metal 验证。** 先试 GitHub 的 macOS runner 能否初始化 Metal。不行就保留本地脚本，合并前手动运行并把结果贴进 PR。仓库是公开的，不要把个人电脑挂成自托管 runner，外部 PR 可能借此在本机执行代码。
3. **随机差分测试。** 随机生成表（含 NULL、空表、重复键、极值、倾斜）和查询（过滤、多表 join、半连接、分组、子查询），比较三方：
   - 同版本、未注册适配器的 DataFusion，作为主要对照，语义完全一致；
   - Cuberel 的吞吐预设，各缓存分别打开和关闭；
   - 每个计划改写单独关闭，便于定位是哪一条规则出错。

   DataFusion 自己也错的情况，用 DuckDB 抽查，并人工排除两者的语义差异。
4. **sqllogictest。** 用注册了适配器的会话跑 DataFusion 55.2 自带的 `.slt` 用例，期望结果不变（EXPLAIN 类用例除外）。
5. **补 `LICENSE-MIT` 和 `LICENSE-APACHE`，更正 README。**

**验收：** 每个 PR 自动跑全量 CPU 测试；差分测试固定种子跑进 CI，随机种子定期跑；累计 10 万条查询没有未解释的差异。故意改坏一条改写规则，测试必须能发现。

**进展（2026-12-20）：完成。** 差分测试见 [differential-tests.md](design/differential-tests.md)。修正后累计约 10 万条随机查询和 DataFusion 全部 504 个 `.slt` 文件没有差异。过程中修了 5 个问题，其中默认预设会让带两侧条件的 `LEFT JOIN` 返回错误的行；有两个是 DataFusion 55.2 自身的错误，注册时绕过。Metal 在 GitHub 上只能编译，用 `scripts/test_metal.sh` 在本地验证。

### 阶段 1：Parquet

**进展（2026-12-20）：完成，见 [parquet.md](parquet.md)；真实 ClickBench 数据在 2026-12-23 [测过](experiments/clickbench-real-2026-12-23.md)。** 实现时改了做法：没有让每条优化都学会读文件扫描（下面的第 2、3 步），而是把查询用到的列解码一次、放进有上限的列缓存，再按内存表规划。所有优化不用改就生效，值域也来自数据本身而不是文件统计。代价是首次查询要解码整列，工作集大于缓存时退回 DataFusion 的直接扫描。真正超出内存的数据仍需要下面第 3 步的做法，等 ClickBench 或用户的数据证明有必要再做。

分四步，每步都可以单独合并。

**第 1 步，能载入。** 打开 `parquet` 和 `compression`，支持 `CREATE TABLE t AS SELECT * FROM 'x.parquet'`。数据仍进内存表，现有优化全部有效。改动小，而且阶段 3 可以马上基于它开始。同时记录编译时间和二进制体积的变化。

**第 2 步，抽出数据源接口。** 把分散在各文件里的 `MemorySourceConfig` 判断收进一个内部接口，行为不变。它回答：

- **身份：** 这份数据是不是同一个不可变快照，用作各缓存的键。内存表是数组地址；文件是路径、大小、修改时间或 ETag，加上 row group 和列。
- **统计：** 行数、列的最小值和最大值、NULL 数，并标明是“可用于证明”还是“只能用于估计”。
- **采样：** 取少量批次，供行数估计使用。
- **借用：** 缓冲区由谁持有，供主机内存计费使用。

验收：TPC-H 的计划和放置逐题不变，性能在噪声以内。

**第 3 步，直接扫描。** 给文件实现上面的接口：

- **值域来自 row group 统计。** 统计写错的文件会让证明失效，进而算错结果。所以在上传时顺带检查每批数据确实落在值域内，越界就报错。没有统计的列按未证明处理。
- **唯一性不能从 Parquet 统计得到。** 可以在收集完 build 侧之后再判断，或者让用户声明主键。前者安全，先做前者。
- **文件在查询中途被替换：** 打开时核对身份，不一致就报错，不能混用两个版本。
- **缓存：** 输入缓存按文件身份、row group 和列作键，重复查询不再解码和上传。
- **字典：** 先评估能否直接复用 Parquet 的字典页。每个 row group 的字典不同，需要合并。

**第 4 步，ClickBench。** 加入 43 条查询，直接从 Parquet 读，对照 DataFusion 和 DuckDB。先用一部分分片跑通，再上完整数据。它多是字符串、宽表和高基数分组，正好检验 TPC-H 没覆盖的部分。

**验收：**
- TPC-H 22 题和 ClickBench 43 题从 Parquet 直接查询，结果全部正确。
- TPC-H SF10 输入缓存命中后，原来在设备上执行的 Q1、Q6、Q15 仍在设备上。
- 第一次给出“从 Parquet 冷查询”和“重复查询”相对 DuckDB 的比值，作为后续基线，不预设目标。

### 阶段 2：内存与并发

**进展（2026-12-20）：完成，见 [memory.md](memory.md)。** 没有做“按峰值预留”和 `RadixAggregateExec` 自己的落盘：内存不足的查询改为独占重跑，并换成 DataFusion 能落盘的聚合与 sort-merge join。SF10 在 4 GiB 上限下只有 Q18 用到，值得时再做原生落盘。

1. **一个总上限。** 用户只设 `memory_limit`。查询内存、主机和设备请求、三个缓存都从中扣除；查询需要内存时先淘汰缓存。统一内存的机器上，设备字节也算在内。
2. **查询级准入，排队而不是失败。** 执行前按计划的峰值一次性预留，不够就按先后顺序等待；单个查询本身就超限时，改用 CPU 计划。不能让算子边持有内存边等待，那样会死锁，这正是现在选择立即失败的原因。
3. **补上落盘。**
   - `RadixAggregateExec` 按分区落盘。它本来就按键的哈希分区，适合逐个分区处理。
   - hash join 内存不够时，先用 sort-merge join 代替，能跑完即可。测出差距后，再决定要不要自己做可落盘的 hash join。
4. **取消与超时。** 现在取消会等已提交的 kernel 跑完，也没有超时。给出查询超时，并测出取消的实际延迟。

**验收：**
- 16 GB 的机器上，`memory_limit` 设为 4 GB，TPC-H SF10 的 22 题从 Parquet 全部正确跑完，进程实际内存与上限之差有记录、可解释。
- 8 个并发会话混合运行 TPC-H，没有资源不足造成的失败。
- 内存充足时，设了上限与没设上限的 TPC-H 性能差距在噪声以内。这要求直接寻址的 join 改为按实际需要的内存判断，而不是见到上限就关闭。

### 阶段 3：可用入口

**进展（2026-12-20）：** 第 2 步的拆分完成。CPU 改写在 `src/datafusion/rewrites.rs`，`AdapterOptions::throughput_cpu()` 不需要执行器。不带 CubeCL 运行时的构建与 `--cpu-placement` 相比，TPC-H SF1 的 22 题几何平均相差 0.8%，同一配置两次运行相差 2.2%。五步都已完成，见 [database.md](database.md)、[cli.md](cli.md) 和 [Python 包](../python/README.md)：`cuberel::connect()` 自动选择线程、内存上限和设备，默认构建不再含 CubeCL 的 CPU 运行时和 LLVM，错误分为用户、资源、中断和内部四类。`sql` 阻塞线程，异步版本叫 `sql_async`。

1. **Rust 连接 API。** 目标形态如下，默认用吞吐预设，其余选项收进高级配置：

   ```rust,ignore
   let db = cuberel::connect()?;
   let batches = db.sql("SELECT count(*) FROM 'hits.parquet'").await?;
   ```

   DataFusion 的 `enable_url_table` 已经能把文件路径当表名。
2. **CPU 改写与设备执行器解耦，再自动选择设备。** 先把 2.4 列出的改写从 `Engine` 里拆出来，没有执行器时也能用。之后有 Metal 就用，没有就走“DataFusion 加 CPU 改写”，默认构建不再需要 CubeCL 的 CPU 运行时和 LLVM。选择结果要能查到，不能悄悄发生。
3. **命令行。** 交互和管道两种用法，支持表格、CSV、JSON 输出，`EXPLAIN` 显示放置，带计时和进度。现有的 `query-profile` 直接接进来。
4. **Python 包。** 用 pyo3 和 Arrow C Data Interface，与 pyarrow、pandas、Polars 之间尽量零拷贝。发布 macOS arm64 和 Linux 的 wheel。
5. **错误信息。** 区分用户错误、资源不足和内部错误。内部错误给出计划和复现方法。

**验收：** 新用户在干净的机器上装好后，不看源码、不写配置，5 分钟内能对自己的 Parquet 文件跑出查询。命令行和 Python 都有端到端测试。不带任何 CubeCL 运行时的构建，TPC-H 性能与 `--cpu-placement` 在噪声以内。

### 阶段 4：持久化

**开工前先决策，** 依据是阶段 1 的测量，以及到时是否真有人需要写入：

|方案|好处|代价|
|---|---|---|
|Parquet 目录加元数据清单|最简单，其他工具可直接读；写临时文件再原子改名，就有原子提交和快照读|只适合单写入者；更新和删除要重写文件|
|接 Iceberg|与现有湖仓互通，格式不用自己设计|多一个大依赖，其版本要与 DataFusion 和 Arrow 对齐；对单机嵌入偏重|
|自研单文件格式|体验最接近 DuckDB，压缩可以为 GPU 解码设计|工作量最大，要长期维护格式兼容和崩溃恢复|

**建议第一种。** 范围限于：建表、删表、追加、`COPY TO`、单写入者、每条语句原子提交、读取看到一致的快照。多语句事务和行级更新暂不做。

只有测出 Parquet 解码成为重复查询的主要成本，而输入缓存又解决不了，才考虑自研格式。

**状态：** 按第一种方案完成，见 [storage.md](storage.md)。

**验收：** 在写入的每个步骤强行杀掉进程，重新打开后只看到提交前或提交后的完整状态。读取和写入并发时，结果始终来自某一个已提交的版本。

### 阶段 5：类型与发布

1. **设备类型按 ClickBench 的落选原因排序。** 放置报告已经记录每个算子为什么留在 CPU，按耗时汇总后再决定先补哪个。候选是 Float64 及浮点比较、Int8/Int16、Timestamp、字符串 join 键和更多字符串函数。Metal 没有原生 f64，Float64 可能不值得上设备。
   **结果：** 目前一个都不补。类型限制影响的查询只占合成数据总时间的 1%，其余时间在高基数分组，见[测量](experiments/clickbench-placement-2026-12-20.md)。真实数据的前 1000 万行上[没有发现反例](experiments/clickbench-real-2026-12-23.md)。
2. **发布 crate。** 需要 CubeCL 的改动进入上游版本，或者以自己的名字发布 fork。两者都先要整理这些改动，哪些能上游要逐项确认。
   **状态：** 没有发布。包的元数据、变更记录和发布步骤已备好，差 CubeCL 的 fork 进入上游，以及项目所有者授权，见 [release.md](release.md)。
3. **文档。** README 改成面向使用者：能做什么、怎么装、怎么查。现有的实验记录移到单独目录，并写明支持的类型、限制和兼容承诺。
   **状态：** 完成，见 [README](../README.md)、[sql.md](sql.md) 和 [CHANGELOG](../CHANGELOG.md)。

**验收：** `cargo add cuberel` 和 `pip install` 都能用；有版本号、变更记录和升级说明。

## 4. 暂不做

- **服务端、分布式、高并发事务写入：** 与嵌入式分析的定位不符。
- **自研 SQL 解析器和优化器：** 继续用 DataFusion，在物理计划上改写。
- **DuckDB 方言和扩展兼容：** 只在用户确实需要时逐项补。
- **自研存储格式：** 条件见阶段 4。

## 5. 主要风险

|风险|影响|应对|
|---|---|---|
|Parquet 的统计比扫描内存表弱|一部分算子退回 CPU，GPU 的收益变小|阶段 1 第 3 步先测 Q1、Q6、Q15；必要时载入后补算统计并缓存|
|抽象数据源时引入性能回退|TPC-H 已有的成绩变差|第 2 步只重构，用计划逐题对照把关|
|升级 DataFusion 的成本|依赖大量物理算子细节，版本固定在 55.2.0|阶段 0 的差分测试和 `.slt` 就是升级的安全网|
|两条线改同一批文件|与性能主线冲突|第 2 步尽快单独合并，不与性能 PR 叠在一起|
|GPU 优势只在少数查询上|定位里的卖点站不住|ClickBench 给出第二组证据，再决定宣传和投入|

## 6. 需要确认的决定

1. 定位是否就是“嵌入式、直接查 Parquet”，而不是完整的事务数据库？本文都以此为前提。
2. 命令行和 Python 先做哪个？本文先做命令行，因为它也方便自己测试。
3. Linux 是否与 macOS 同等支持？它决定 CPU 回退路径要打磨到什么程度。本文假设 Linux 能正确运行，并得到 CPU 侧的改写，但不承诺 GPU 加速。
