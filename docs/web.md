# 在浏览器里运行（原型）

`web/` 把 cuberel 编译成 wasm，在网页里执行 SQL，并把一部分计算放到 WebGPU 上。它是原型，用来验证可行性，接口和页面都会改。

## 构建和打开

需要三样东西：

- Rust 的 wasm 标准库：`rustup target add wasm32-unknown-unknown`。
- 版本与 `Cargo.lock` 一致的 `wasm-bindgen`：`cargo install wasm-bindgen-cli --version 0.2.130 --locked`。
- 能生成 wasm 的 C 编译器，用来编译 zstd。Mac 自带的 clang 不行，要用 Homebrew 的 LLVM（`brew install llvm`）：

```sh
export CC_wasm32_unknown_unknown="$(brew --prefix llvm)/bin/clang"
export AR_wasm32_unknown_unknown="$(brew --prefix llvm)/bin/llvm-ar"
web/build.sh
python3 -m http.server --bind 127.0.0.1 --directory web/dist 8123
```

然后打开 <http://localhost:8123>。WebGPU 只在安全上下文里可用：`localhost` 或 HTTPS。没有 WebGPU 时页面照常工作，全部在 CPU 上执行。

## 演示页

<http://localhost:8123/demo.html>（[demo.html](../web/demo.html)）是给别人看的页面，首页则用来试验和测时间。

- **联动图表：** 地图、小时、周、车费和区域五张图，选中其中一段，其他图按这个条件重算。每次拖动都重新执行 SQL，没有预先算好的汇总。拖得比算得快时，只算最新的状态。
- **CPU 和 GPU 可以切换，** 也可以让同样的 SQL 在两边各跑几次，给出中位数。
- **不用自己写 SQL：** 有分好类的现成问题，每张图也能给出它现在的 SQL。打开自己的 Parquet 文件后，页面按列的类型给出几条查询。
- 每条查询的结果在 CPU 和 GPU 上核对过才显示。所以现成的问题要让结果确定：排序写全，不对浮点数求和，不用近似函数。
- 数据是虚构的：[trips.rs](../web/src/trips.rs) 在 wasm 里生成一座城市的出租车行程，每次都一样。
- 地图用 `Database.draw(sql, bounds)` 画，`bounds` 固定坐标轴的范围，也省掉求最小值和最大值的那次查询。

## 打开 Parquet 文件

页面可以打开本地的 Parquet 文件，也可以打开 URL。文件名就是表名（小写，其他字符换成 `_`）。代码里是 `Database.add_parquet(name, source)`，`source` 是 `File`、别的 `Blob` 或 URL。

- 文件不会整个读进内存：先读文件尾，再按查询用到的列读。URL 用 HTTP 范围请求。
- 服务器不支持范围请求，或不给出文件长度时，打开时就下载整个文件。
- 别的网站上的文件，要那台服务器允许跨域访问（CORS）。
- 解码后的列放进 `ColumnCache`，上限 1 GiB。估计超过 16 MiB 的列，第二次用到时才保留，见[首次扫描](parquet.md#首次扫描)。行组往往比较小，缓存把它们拼成最多约 100 万行一批（`ColumnCache::with_array_rows`），这样 GPU 请求少而大。
- 同名的表再打开一次，就换成新文件。

勾选“留在浏览器里”后，打开的文件会复制到浏览器给这个网站的私有文件系统（OPFS），下次打开页面时表还在：

- 每张表是一个 Parquet 文件（[storage.js](../web/storage.js)）。URL 会整个下载，之后不再用网络。
- 写入要么全部成功，要么不变：先写到临时文件，写完才替换。失败时还是原来的表。
- 同一个数据库一次只能在一个页面里打开。
- 空间不够时，浏览器可能删掉整个网站的数据。页面可以调用 `navigator.storage.persist()` 请求保留，这里没有调用，因为有的浏览器会弹窗询问。

## 后台线程和取消

数据库在 Web Worker（[worker.js](../web/worker.js)）里，查询时页面照常响应。

JavaScript 只在 wasm 把线程还回来之后才处理下一条消息，所以查询每算约 30 ms 就停一下（[pace.rs](../web/src/pace.rs)），这时才收得到“取消”。能停的位置在两批数据之间：CPU 算子读扫描的地方都插了 `YieldExec`，GPU 算子每次等设备时也会停。基数排序每做完一段也停。一批数据的计算、仍由 DataFusion 做的排序中途停不下来，取消会等它做完。在 602 万行的表上试过几条查询，取消都在 0.25 秒内生效。

连接用一批数据就可能算很久，所以还有两处能停（[yields.rs](../src/datafusion/yields.rs)）：

- CPU 上有等值条件的连接，每产出一批就能停。
- 比较很多行、却不一定产出结果的连接（带其他条件的、`EXISTS` 这类半连接、没有等值条件的），`YieldExec` 把探测端的批次切成小片，按上一片用的时间决定下一片多大：有等值条件的每片约 10 ms，没有的约 0.25 秒。

没有等值条件的连接，片越小越慢：每片 1366 行时慢 25%，再小就要慢两倍。所以只有 1366 行也要算 1 秒以上时才切得更小，这种查询本来就要几分钟。在 100 万行和 400 万行的表上自连接，取消都在 0.25 秒内生效；一边是 6 万到 48 万行、另一边 100 万行时，最长 0.36 秒。

## 从 GPU 内存直接画图

页面上的“画图”把查询结果画成散点。结果要有两列数值：x 和 y。代码里是 `Database.set_canvas(canvas)` 和 `Database.draw(sql)`，`canvas` 是一个 `OffscreenCanvas`。

- 整条查询是 GPU 上的过滤和投影、两列都是 `Int32` 或 `Float32` 时，结果留在显存里（`CubeExec::collect_on_device`），着色器（[points.wgsl](../web/src/points.wgsl)）直接读那几个缓冲区。CPU 只知道有多少行。
- 其他查询先在 CPU 上得到结果，转成 F32，再上传一次。页面写明走的是哪条路。
- 不给出坐标轴的范围时，要另算一次最小值和最大值。有 NULL 的行不画。
- 两条路画出来的图逐像素相同，在带 NULL 的列、浮点列和空结果上核对过。

## 当成 npm 包用

`web/build.sh` 生成的 `web/dist` 也是一个 npm 包，还没有发布。接口见 [index.d.ts](../web/npm/index.d.ts)，用法见[包的说明](../web/npm/README.md)：

```js
import { connect } from "cuberel";
const db = await connect();
await db.addParquet("trips", file);
const bytes = await db.query("SELECT count(*) FROM trips");
```

- 表和结果都用 Arrow IPC 格式传递，包本身没有依赖。读结果用 `apache-arrow` 的 `tableFromIPC`。
- JavaScript 通常把字符串写成字典，加表时换成普通字符串（[interchange.rs](../web/src/interchange.rs)），否则很多算子用不上 GPU。
- 每条查询默认在 GPU 上执行，用到的列留在显存里；`gpu: false` 只用 CPU。
- 值用参数传，不要拼进 SQL（[query.rs](../web/src/query.rs)）：`db.query("SELECT * FROM trips WHERE zone = $1", { parameters: [zone] })`，或者用 `$zone` 和 `{ parameters: { zone } }`。没有小数部分的 `number` 和 `bigint` 是 `BIGINT`，其他 `number` 是 `DOUBLE`，`Date` 是 UTC 的时间戳，`Uint8Array` 是 `BINARY`；小数和日期写成字符串。`undefined` 和别的对象会报错。
- 查询按调用的顺序一条一条执行，用 `AbortSignal` 取消。
- `connect("名字")` 打开一个留在浏览器里的数据库。`addParquet` 复制文件，`addArrow` 把表写成 Parquet。
- 本地试用：`npm pack ./web/dist` 得到一个能安装的文件。`package.json` 里有 `private`，发布前要去掉，并附上本项目和所有依赖的许可证。

## 哪些在 GPU 上

|计算|位置|
|---|---|
|`WHERE` 和投影，整数、日期、时间戳、小数、布尔的比较，整数和小数的加减乘|GPU|
|整数除以常数和取余；时间戳和日期的 `date_trunc`、`date_bin`、`extract`|GPU。时间戳要是 UTC 或不带时区的|
|全局汇总：整数、日期、小数的 `count`、`sum`、`min`、`max`、`avg`|GPU。取值范围跨度达到 2³² 的 `min` 和 `max` 除外|
|`GROUP BY` 整数、日期、时间戳、布尔和字符串列，以及上面这些表达式，汇总同上|GPU|
|等值连接：内、外、半、反连接，键是 32 位或 64 位整数、日期、时间戳|GPU 上建表和匹配，CPU 按匹配结果取列|
|内连接、右半和右反连接之后的汇总和分组，构建侧的键唯一|全部在 GPU 上，见[对连接的结果分组](design/sql-group-by.md#对连接的结果分组)|
|读很多列的 `GROUP BY` 或表达式，键很多的连接|CPU：WebGPU 的一个内核只能绑定 8 到 10 个缓冲区。可空列占两个，分组表和它的键也要占几个|
|`DOUBLE` 列的比较|GPU|
|浮点数的运算、汇总和分组|CPU：各平台都如此，见 [SQL 语义](design/sql-semantics.md)|

不经过 SQL，用 `Executor` 和 `Pipeline` 可以在 WebGPU 上对 F32 做过滤、投影和全局汇总，读结果用 `DevicePipeline::materialize_async`。页面上的“不经过 SQL 的对比”就是这样算的。

## 与原生版的差别

- WGSL 只有 32 位整数。I64 在内核里是两个 32 位字，加、减、乘、比较都用字来算（[wide.rs](../src/wide.rs)），8 位和 16 位的列从它们所在的字里取出来。原生设备有这些类型，不走这条路；要在原生设备上测它，设环境变量 `CUBEREL_TEST_INPUT_WORDS=1`，需要 `cpu` 功能。
- 等待设备的代码只有一份异步实现（[completion.rs](../src/completion.rs)）。原生版在工作线程里用 `block_on` 等它，浏览器里直接 `await`。同步的 `materialize`、`complete`、`probe` 等在浏览器里会 panic，它们各有一个异步版本。
- 规划时就检查设备的上限（[global.rs](../src/datafusion/global.rs)、[group.rs](../src/datafusion/group.rs)、[join.rs](../src/datafusion/join.rs)），放不下的算子留在 CPU，不会到执行时才失败。
- WebGPU 拒绝一个内核时只发一个事件，不返回错误，后面的结果就是错的。页面收到这种事件时让正在执行的查询失败。
- 只有一个线程，也没有 tokio 运行时，所以 `target_partitions` 必须是 1，也不能用 `AdapterOptions::throughput`：它在 CPU 上的 `GROUP BY` 会创建任务。页面用 `with_group_aggregate_placement` 和 `with_join_placement` 把分组和连接放到 GPU，并打开那套预设里减少等待和上传的选项：窗口模式的全局汇总（只有它会用显存里留着的列）、一次读回所有汇总、没有 NULL 的列不传有效位。
- 没有 `LIMIT` 或 `OFFSET` 很大的排序和窗口函数里的排序，与原生版一样用基数排序（[sort.rs](../src/datafusion/sort.rs)）。没有任务可用时，它一段一段地做，每段之后停一下。窗口函数本身也与原生版一样按整列计算（[window.rs](../src/datafusion/window.rs)）。
- DataFusion 用任务合并多个分区（`UNION ALL`），浏览器里改成一个接一个地读。仍由 DataFusion 做的完整排序（第一个排序键是二进制、列表等类型）之前先把小批次拼成约 100 万行一批，否则它按批次累加的内存记账会超出 32 位的 `usize`。两件事都由 `OneThreadRule` 完成（[yields.rs](../src/datafusion/yields.rs)）。
- wasm 最多用 4 GB 内存。申请不到内存时程序当场停下，查询永远不返回，所以大小不定的结果要先知道有多大。连接每次最多取回约 800 万个匹配，剩下的探测行再查一次（[join.rs](../src/datafusion/join.rs) 的 `REQUEST_PAIRS`），原生版也这样。几个连接串在一起时，下层连接的匹配要留到最后，在浏览器里超过 `max_host_bytes`（512 MB，约 6700 万个匹配）就报错。
- 没有文件系统，`cuberel::connect` 用不了。页面用 `SessionContext` 加 `datafusion::register`，文件由 [files.rs](../web/src/files.rs) 提供。
- 内核在第一次用到时才编译，所以一条查询在 GPU 上的第一次执行明显更慢。npm 包的 `query` 因此先在 CPU 上执行没见过的查询，空闲时才在 GPU 上准备，见[选 CPU 还是 GPU](#选-cpu-还是-gpu)。
- `EXPLAIN ANALYZE` 在 DataFusion 里也用任务。它在优化之后才套到查询外面，规则看不到，所以规划完要再调用 `without_tasks`。

## 选 CPU 还是 GPU

`query(sql)` 没有指定 `gpu` 时，由实测决定（[choice.rs](../web/src/choice.rs)）：

1. 没见过的查询在 CPU 上执行。只有常数或参数的值不同的查询算同一条。
2. 数据库空闲 30 ms 后，在 GPU 上把它执行三次，结果丢掉。如果它在 CPU 上只执行过一次，先在 CPU 上再执行一次，因为第一次可能包含了读文件。GPU 上的前几次会编译内核、编码并上传列，最后一次的时间就是以后的时间。
3. 以后哪边快就用哪边。GPU 连续两次比 CPU 最快的一次慢，就换回 CPU。在 GPU 上出错的查询改在 CPU 上重新执行，以后也留在 CPU。

新的查询一来，准备工作在几十毫秒内停下，已经编译和上传的部分留着。给长字符串列编码要零点几秒到几秒，它本来发生在规划时，中途停不了；准备时由 `plan_in_steps` 拆成小步，编了一半的下次接着编。

拖动滑块时，查询一条接一条地来，每次准备都会被打断。但准备好的部分越来越多，所以准备开始过三次以后，下一条真正的查询就在 GPU 上执行，用它的时间来决定。CPU 上不到 4 ms 的查询不试 GPU，因为一次请求的来回就要这么久。增加、替换或删除表以后，全部重新开始。

原生版的[代价模型](../src/datafusion/cost.rs)靠常数估计，那些常数是在一种机器上测出来的。浏览器里的 GPU 从手机到独立显卡都有，所以不估计，直接测。

## 文件大小

wasm 文件 67.5 MB，gzip 后 15.0 MB，所以网站要压缩后再发送。其中的 SQL 解析器、规划器和内核编译器在一条查询里只执行一次，按体积编译（`Cargo.toml` 里的 `[profile.web.package]`）；处理数据的包仍然按速度编译。全部按速度编译时是 108.3 MB 和 19.6 MB，查询并不更快。

## 测试

```sh
web/build.sh
python3 web/test/check.py
```

[check.py](../web/test/check.py) 在没有窗口的 Chrome 里打开检查页，先试一遍包的接口（[api.js](../web/test/api.js)），再让数据库执行随机生成的查询（[queries.js](../web/test/queries.js)），每条都在 CPU 和 GPU 上各执行一遍，核对行是否相同。`--seed` 换一批查询，`--queries` 和 `--rows` 改数量。

CI 的 `web` 任务也这样检查。那里没有 GPU，用 `--software` 让 Chrome 在 CPU 上模拟 WebGPU。

## GPU 在浏览器里更有优势吗

计算量大时是的，简单扫描时不是。下表是 2026-12-23 在 Apple M1（8 核）上测的，400 万行，单位毫秒，数据已在显存，时间算到结果回到 CPU 为止。同一套计算（[workloads.rs](../web/src/workloads.rs)）在应用内置的 Chromium 156 里和原生程序 `examples/browser_workloads.rs` 里各跑三轮，每轮取 15 次的中位数，表中是三轮的中位数。原生 8 线程三轮最多相差 21%，其他各列在 10% 左右以内。CPU 一侧是能向量化的手写循环，不是 SQL 引擎。

|计算|wasm 单线程|WebGPU|CPU / GPU|原生单线程|原生 8 线程|Metal|8 线程 / Metal|
|---|---:|---:|---:|---:|---:|---:|---:|
|I32 过滤后求和|0.5|3.8|0.13|0.5|0.6|1.7|0.36|
|F32 3 次运算后求和|1.0|6.8|0.15|0.8|0.9|4.4|0.21|
|F32 32 次运算后求和|5.0|6.5|0.77|4.9|1.2|3.9|0.32|
|F32 120 次运算后求和|28.0|6.5|4.3|27.1|5.4|3.9|1.4|
|F32 过滤加投影，读回所有行|3.6|7.0|0.51|3.1|1.9|7.1|0.27|

- **wasm 不慢，只是没有多线程。** 单线程的 wasm 和原生单线程几乎一样快。原生版能用 8 个线程，所以计算重时 GPU 只快 1.4 倍，浏览器里快 4.3 倍。
- **简单扫描的瓶颈是内存带宽，** GPU 帮不上忙：一个 CPU 核每秒已经能读 50 到 60 GB，而 GPU 用的是同一块内存。
- **浏览器里每次请求大多多花约 2 ms。** 100 万行时，同样的求和在 Metal 上是 0.6 ms，在 WebGPU 上是 2.4 ms。请求要大，来回要少。
- **上传很贵：** 这五列共 80 MB，原生 21 ms，浏览器 35 到 41 ms。只查一次的数据不值得上传。
- **GPU 一侧还没有调到最好。** F32 的过滤、计算、求和是分开的几遍，所以 3 次运算和 120 次运算花的时间几乎一样。
- 过滤和求和的一次请求最多约 419 万行：WebGPU 每个维度最多 65535 个工作组。分组表和连接表可以更大，它们的内核按二维派发。

## SQL 初测

2026-12-23，Apple M1，应用内置的 Chromium 156，页面上的示例各运行 7 次的中位数，单位毫秒。CPU 是单线程、开了 SIMD 的 wasm。只测了一轮，用来看量级，不能当作正式基准。“多个条件”两行后来重测过，在没有窗口的 Chrome 159 里跑了三轮，每轮取 9 次的中位数。

|查询|行数|CPU|GPU，每次上传|GPU，数据已在显存|
|---|---|---:|---:|---:|
|过滤并取列|100 万|4.5|12.3|4.9|
||400 万|15.2|31.9|16.2|
|过滤后汇总（5 组）|100 万|10.4|8.5|4.7|
||400 万|31.5|22.7|6.1|
|很多分组（2 万组）|100 万|15.1|8.2|6.0|
||400 万|49.2|20.7|9.3|
|连接后汇总|100 万|8.8|21.3|14.3|
||400 万|24.9|44.9|31.5|
|多个条件的全局汇总|100 万|20.4|10.4|6.5|
||400 万|72.9|29.1|14.9|
|64 位整数的过滤和分组|100 万|32.2|8.0|4.1|
||400 万|122.0|23.2|5.9|

- **汇总和分组最适合 GPU：** 只读回几行结果。400 万行时，连上传也算进去快 1.4 到 5 倍，数据已在显存时快 4.9 到 20 倍，用到 64 位乘法的查询差距最大。
- **过滤取列还是 CPU 快一些：** 选中的行要读回来。返回行的连接也一样，还要在 CPU 上按匹配结果取列。连接之后直接汇总或分组的，现在全在 GPU 上，比表里快得多，见[路线图第 2 项](roadmap-browser-gpu.md#2-连接后分组留在显存)。
- 规划器用列的取值范围证明 32 位运算不会溢出时，内核不检查溢出。证明不了的要给每行写一个 4 字节的标记并读回来：“多个条件的全局汇总”原来就是这样，400 万行多读 38 MB，要 28.7 ms。
- 取值范围小的列按 8 位或 16 位上传，三列 32 位整数的 400 万行只有 20 MB。
- 显存里留着输入的列和连接的构建侧，不留连接的结果。

wasm 文件 106 MB，gzip 之后 18.8 MB。

用随机生成的查询核对过 CPU 和 GPU 的结果：汇总、分组和各种连接，一半左右的表达式要用 64 位整数，共 776 条，741 条用到了 GPU，没有差别。另外核对了 400 万行的连接、220 万个分组，和几个 Parquet 文件里带 NULL 的整数、小数和日期。
