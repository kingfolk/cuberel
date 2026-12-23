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

## 哪些在 GPU 上

|计算|位置|
|---|---|
|`WHERE` 和投影，32 位整数、日期的比较和加减|GPU|
|用到 I64、U8、U16 的表达式|CPU：WGSL 没有这些类型。SQL 的整数字面量是 I64，所以 `amount - 5` 也在 CPU，`amount - CAST(5 AS INT)` 在 GPU；`amount > 5` 不受影响|
|读很多可空列的表达式|CPU：WebGPU 的一个内核只能绑定 8 到 10 个缓冲区，可空列要占两个|
|I32 乘法|CPU：没有 I64 时，CubeCL 算出的高位不对，会误报溢出|
|浮点数的比较和运算|CPU：各平台都如此，见 [SQL 语义](design/sql-semantics.md)|
|汇总、`GROUP BY`、连接|CPU：这些算子等待设备时会阻塞线程，浏览器不允许|

不经过 SQL，用 `Executor` 和 `Pipeline` 可以在 WebGPU 上做 F32 的过滤和投影，读结果用 `DevicePipeline::materialize_async`。页面上有这个例子。

## 与原生版的差别

- 等待设备的代码只有一份异步实现（[completion.rs](../src/completion.rs)）。原生版在工作线程里用 `block_on` 等它，浏览器里直接 `await`。同步的 `materialize`、`complete` 在浏览器里会 panic。
- 只有一个线程，也没有 tokio 运行时，所以 `target_partitions` 必须是 1，也不能用 `AdapterOptions::throughput`：它的 `GROUP BY` 会创建任务。
- 没有文件系统，`cuberel::connect` 用不了。页面用 `SessionContext` 加 `datafusion::register`。
- 查询在网页的主线程上运行，CPU 部分执行时页面不响应。
- 内核在第一次用到时才编译，所以一条查询的第一次执行明显更慢。

## 初测

2026-12-23，Apple M1，应用内置的 Chromium 156，页面上三个示例各运行 7 次的中位数，单位毫秒。CPU 是单线程、开了 SIMD 的 wasm。只测了一轮，用来看量级，不能当作正式基准。

|查询|行数|CPU|GPU，每次上传|GPU，数据已在显存|
|---|---|---|---|---|
|过滤并取列|100 万|4.7|22.7|5.2|
||400 万|15.8|57.6|19.9|
|过滤后汇总|100 万|9.8|23.2|10.6|
||400 万|32.4|62.8|37.6|
|多个条件，六次加减|100 万|20.9|24.4|12.8|
||400 万|76.7|73.6|45.9|

- 上传是主要开销。数据不在显存里时，只有计算最重的那条查询能和 CPU 持平。
- 数据已在显存、计算又多时，GPU 快约 1.6 倍；简单的过滤仍是 CPU 略快。
- 不经过 SQL 的 F32 过滤加投影，100 万行：CPU 上手写的循环 1.4 ms，GPU 计算并读回 3.0 ms，另加上传 13.1 ms。

wasm 文件 106 MB，gzip 之后 18.8 MB。

用随机生成的 600 条查询核对过 CPU 和 GPU 的结果（408 条用到了 GPU，其中 62 条的列里有 NULL），没有差别。
