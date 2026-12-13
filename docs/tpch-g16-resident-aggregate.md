# G16 — 设备匹配行直接交给聚合

G15 的 SelectedJoinProbe 现在提供 matched_selection()，把唯一键连接成功的探测行保留为设备选择。它可以直接交给已有 aggregate_selected，形成设备上的 Filter → Join → SUM/COUNT 链，中间无需把匹配行号和载荷取回主机再上传。

匹配标记内核按设备选择计数读取已初始化的匹配前缀，其余容量位置写零。随后复用设备 ScanSelected/ScatterSelected，把成功的匹配映射回原始源行号。新选择保留上游谓词的完成与错误依赖，并与原始批次保持相同的源身份。聚合仍在完成全部检查后导出标量。

资源预检在新掩码和扫描工作区分配之前完成，包含输入、上游依赖和新中间缓冲区。绑定数量不足时拒绝。空选择、空表及源容量为零时均保持 COUNT 为零、SUM 为 NULL 的语义。谓词的 checked-I32 错误在匹配压缩后仍可观察。

CPU 和 Metal 库、join、聚合、选择及预算回归共 188 项通过。

独立 Rust 对照覆盖空输入、空构建表、重复探测键、未命中、不同选择率、8,193 行跨块输入和负值求和。计数器确认提交聚合前零回读、零重复输入上传。

```sh
cargo test --release --locked --all-features --lib --test join --test aggregates --test selection --test budgets -- --test-threads=1
```

这是多个设备内核之间的交接，当前可聚合探测侧的载荷。它保留 G15 的非 NULL I32/I64 键和唯一构建键限制，没有增加一般的构建侧载荷读取。DataFusion 的自动 SQL 组合路径仍需后续接入，因此本阶段不声明 TPC-H 端到端提速。
