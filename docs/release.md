# 发布

目前没有发布过。Rust 用户通过 git 依赖使用，Python 用户从源码构建。

## 还缺什么

|去处|状态|
|---|---|
|GitHub Release 附带 wheel|推送 `v*` 标签后由 [wheels.yml](../.github/workflows/wheels.yml) 构建 macOS arm64 和 Linux x86_64、arm64 的 wheel，存为构建产物。不会自动上传到任何地方|
|PyPI|技术上没有障碍：wheel 已经包含全部依赖。需要项目所有者注册包名并授权|
|crates.io|**不能发布。** crates.io 不接受 git 依赖，而 Cuberel 依赖 CubeCL 的一个 fork|

### CubeCL 的 fork

固定的版本在上游 `0.12.0-pre.3` 之后的一次提交上，加了 6 组改动：

1. 提交一个流的工作而不等待它完成。
2. Metal 上主机写入只等写同一处的工作。
3. Metal 并发派发，只在内核互相冲突时设屏障。
4. `Client::queue_compile`，提前排队编译。
5. Metal 上原地写入和读回，不经过暂存缓冲。
6. 空闲流的同步，以及不等待设备的计时窗口。

两条出路：

- **进入上游（建议）。** 逐项提 PR，合并后等上游发布含这些改动的版本。1、3、4 改的是公共接口，需要与上游讨论；2、5、6 只在 Metal 后端内部。
- **以别的名字发布 fork。** CubeCL 的工作区有十多个互相依赖的 crate，都要改名并持续跟进上游。只有上游不接受时才值得。

`database` 功能只用 Metal 后端，所以上游只要有 Metal 部分就够。

## 发布一个版本

1. 改 [Cargo.toml](../Cargo.toml) 和 [python/Cargo.toml](../python/Cargo.toml) 里的版本号，两者相同。
2. 把 [CHANGELOG.md](../CHANGELOG.md) 的 “Unreleased” 改成版本和日期。凡是使用者要改代码、或者旧数据库受影响的，写明怎么做。
3. 如果磁盘格式变了：清单里的 `format` 加一，保留读旧格式的代码，用上一个版本写一个测试数据库放进 `tests/storage_v<N>`。已有的测试数据库不要重新生成。
4. CI 没有可用的 GPU，在 Mac 上跑 `scripts/test_metal.sh`。
5. 合并后打标签 `v<版本>` 并推送，从 `wheels.yml` 取得 wheel，在干净的环境里装一次：

   ```sh
   python3 -m venv /tmp/try && /tmp/try/bin/pip install cuberel-*.whl && /tmp/try/bin/python -c "import cuberel; print(cuberel.sql('SELECT 1'))"
   ```
