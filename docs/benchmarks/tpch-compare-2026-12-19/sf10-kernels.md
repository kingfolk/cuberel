|微查询|cuberel 稳态 ms|datafusion 稳态 ms|duckdb 稳态 ms|gpudb-force 稳态 ms|Cuberel 设备时间 ms（剖析进程稳态 ms）|gpudb 内核 ms|Cuberel 设备节点|gpudb 路径|首次 Cuberel / gpudb ms|全部正确|
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
|sum|29.0|20.4|9.8|31.6|133.5 (2644.2)|28.8|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|292.2 / 544.4|True|
|filter_sum|36.4|32.9|16.4|34.7|148.7 (2787.5)|31.7|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|380.8 / 702.8|True|
|group_low|149.2|151.9|135.6|19.8|0.0 (150.9)|18.5|0|the resident GROUP BY|287.9 / 2821.8|True|
|group_mid|70.3|367.4|393.2|281.1|57.5 (75.4)|265.9|1|the resident GROUP BY|404.4 / 1671.6|True|
|group_high|721.8|1124.0|305.1|544.8|0.0 (906.3)|168.7|0|the resident GROUP BY|671.9 / 1881.5|True|
|join_small|85.0|184.9|120.1|7.9|0.0 (83.8)|6.0|0|a key join materialised on the device|86.8 / 510.7|True|
|join_large|271.8|940.6|546.3|29.3|0.0 (275.1)|28.1|0|a key join materialised on the device|299.8 / 3215.1|True|
