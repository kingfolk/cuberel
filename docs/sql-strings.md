# 字典编码的字符串列（B4）

TPC-H 里事实表上的字符串列（`l_returnflag`、`l_linestatus`、`l_shipmode` 等）基数都很低，维表上的字符串运算可以留在 CPU。所以设备上不处理字符串本身：每个字符串列先按快照编码成 I32 码，设备只看到码。

适用范围：全局聚合（`CubeAggregateExec`）、分组聚合（`CubeGroupAggregateExec`）以及过滤 / 投影片段（`CubeExec`）的单列字符串谓词；字符串输出仍从原 Arrow 列按行号提取。行片段的字典采样与 code lineage 见 [G3](tpch-g3-string-filters.md)。

## 字典

- **何时建**：放置时（物理优化规则里）。字符串列必须来自不可变的 MemTable 快照（`DataSourceExec` + `MemorySourceConfig`，中间只允许 Repartition / CoalescePartitions），这也是行数上界证明的前提。只对查询实际读到的列建字典。
- **内容**：快照里这一列所有非 NULL 的不同值，**按字节序排序**，码为 `0..n`。所以码的大小顺序就是 DataFusion 的字符串比较顺序。NULL 仍是 NULL（走有效性位图），不占码。
- **类型**：Utf8、LargeUtf8、Utf8View 都接受，字典保存成与列相同的类型，解码出的列类型与 DataFusion 计划一致。
- **上限**：一列最多 2^24 个不同值，超出则留在 CPU（`dictionary_limit`）。
- **缓存**：每个适配器（`Engine`）一个缓存，最多 64 个字典，最久未用的先淘汰。键是快照里每个数组的缓冲区地址、长度、值缓冲和有效性位图。字典持有这些数组的克隆，所以它们的缓冲区不会被改写或释放，地址相同就是同一份数据（与[输入缓存](benchmarks/sql-input-cache.md)的论证相同）。同一个会话里，第二次规划同一张表时直接命中，不再扫描。
- **成本**：建字典时扫描一遍这一列并编码所有快照数组（每行一次哈希查找），之后每个查询都不再处理字符串。

## 执行时的编码

数据源输出的每个批次，在拼接成请求之前就把读到的列投影出来，字符串列换成码（`GlobalPlan::input_batch`）：

- 如果这个数组是某个快照数组或它的切片（每行缓冲在快照数组的范围内、按整元素对齐，值缓冲和有效性位图也是同一块、同一位置），直接切片取出缓存好的码，零拷贝。
- 否则通过惰性构建的哈希索引按值查找（指标 `dictionary_misses` 计数）。值不在字典里就报执行错误：快照变了，证明不再成立。CPU 不重跑。

先编码再拼接，是因为拼接会生成新数组，切片识别就失效了。

## 谓词

只引用**一个**字符串列（加上字面量）、结果为 Boolean、并且确定性（没有 volatile 函数）的子表达式，交给 DataFusion 自己在字典上求值：

1. 把表达式里的这一列换成一个单列批次：字典的每个值一行，最后再加一行 NULL；
2. 求值，得到每个码的 TRUE / FALSE，以及输入为 NULL 时的结果；
3. TRUE 的码合并成连续区间，翻译成码上的比较：`c = a`、`c >= a AND c <= b`，各区间之间 OR。一个都不匹配时是 `c < 0`。

所以 `=`、`<>`、`<`、`IN`、`NOT IN`、`LIKE`、`ILIKE`、`substr(...)` 或 `||` 之后的比较、`IS NULL OR ...` 等形状都按 DataFusion 的语义处理，不需要在设备上实现字符串函数。字面量不在字典里也没有问题（例如 `flag = 'Z'` 就是没有匹配的码）。

NULL 语义：

- 列可以为 NULL、而谓词在 NULL 输入上为 NULL 时，码比较本身就给出 NULL。
- 在 NULL 上为 TRUE（例如 `flag IS NULL OR flag = 'R'`）时变成 `c IS NULL OR 区间`；为 FALSE 时变成 `c IS NOT NULL AND 区间`。
- 某个非 NULL 值的结果是 NULL（区间表示不了），整个表达式留在 CPU。

限制：

- 至多 16 个区间时使用码比较；超过时改用每个码一位的只读位图，设备以码索引 word 后测试 bit。前缀 LIKE 通常只需一个区间；散落的后缀 / 中缀匹配不再因区间数被拒绝。NULL 输入的结果独立保留，非 NULL 字典值若产生 NULL 仍留在 CPU。见 [位图实现契约](lingodb-01-dictionary-bitmaps.md)。
- 两个字符串列之间的比较（`flag = status`）、字符串结果的表达式（`flag || status` 作为分组键或输出）、字符串的 MIN / MAX 都留在 CPU。

## 分组键

`GROUP BY` 的键可以是一个字符串**列**（不能是表达式），设备上按它的码分组，与其他键（Int32 表达式或字符串列）组成多列键（见 [GPU GROUP BY](gpu-group-by.md#多列键c2)）。输出时用字典把码解码回原来的字符串类型（`take`），NULL 码输出 NULL。EXPLAIN 里 `string_keys=` 是字符串键的个数。

```sql
SELECT l_returnflag, l_linestatus, sum(l_quantity), count(*)
FROM lineitem WHERE l_shipdate <= ...
GROUP BY l_returnflag, l_linestatus
```

## 性能

[测量报告](benchmarks/gpu-group-by-c2.md)：6M 行、Utf8View，Q1 形状的设备 4 分区 41.1 ms，DataFusion 4 分区 32.0 ms（1 分区时设备 39.4 对 115.1 ms）；冷启动时为快照建字典加编译约 0.43–0.69 s，之后 `dictionary_misses` 为 0。只在一个字符串列上做等值 / IN 过滤时 DataFusion 快得多（6.9 对 28.9 ms），设备的时间主要是每个小批的固定开销。

## 没做的

- 计划里的“码 → 新码”查找表（`SUBSTRING(c_phone, 1, 2)` 作为分组键，Q22）需要设备端 gather，还没有做；这类键留在 CPU。
- 原生逐行字符串比较、字符串输出计算不在设备上执行；低基数列仍优先读 I32 字典码。

```sh
cargo test --release --locked --all-features --test datafusion_strings
```
