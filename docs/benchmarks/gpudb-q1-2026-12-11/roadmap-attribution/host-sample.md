# Q1 warm 主机端采样（macOS `sample`，2026-12-12）

命令：`TPCH_INPUT_CACHE_MIB=512 target/release/examples/tpch metal 1 1 1,1,...`（120 次 Q1），启动 12 s 后 `sample <pid> 8`，1 ms 间隔。
同一进程里每次还会跑一次 DataFusion CPU 对照（约 440 ms），8 s 内大约 16 次 cuberel Q1；下面的计数除以 16 只是量级估计。
采样时 1 分钟 load 在 10–13（其他会话的负载），adapter ms 为 27–43，高于安静时的 12.7。

| 帧（CubeGroupAggregateExec 的流 / worker 之下） | 样本 | ≈ ms/查询 |
|---|---:|---:|
| 流总计（gather 线程） | 151 | 9.4 |
| `GlobalPlan::input_batch`（投影 + `Dictionary::encode`，命中时也做） | 74 | 4.6 |
| `materialize → complete → completion::synchronize`（等推迟的 GPU 工作） | 65 | 4.1 |
| worker `run_observed`（另一线程） | 51 | 3.2 |
| └ `accumulate_filtered`（launch、绑定布局） | 24 | 1.5 |
| └ drop `Source`（释放命中请求保留的输入切片） | 23 | 1.4 |
| `MemoryStream` / `BatchSplitStream` 取批 | 19 | 1.2 |
| `InputCache::pin_parts` + `get` + `commit` + key/pin drop | 45 | 2.8 |
| `rewrite_at`（规划） | 13 | 0.8 |
| `ExpressionKernel::identity`（每次 launch 计算 kernel 身份） | 13 | 0.8 |
