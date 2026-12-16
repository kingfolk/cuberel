|微查询|cuberel 稳态 ms|datafusion 稳态 ms|duckdb 稳态 ms|gpudb-force 稳态 ms|Cuberel 设备时间 ms（剖析进程稳态 ms）|gpudb 内核 ms|Cuberel 设备节点|gpudb 路径|首次 Cuberel / gpudb ms|全部正确|
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
|sum|3.7|2.4|1.3|12.5|13.9 (266.8)|11.7|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|179.2 / 95.3|True|
|filter_sum|4.5|4.6|2.1|12.0|15.1 (279.8)|10.9|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|187.5 / 107.3|True|
|group_low|4.6|17.9|14.3|3.4|1.2 (4.8)|2.7|1|the resident GROUP BY|288.2 / 271.9|True|
|group_mid|7.9|8.9|12.8|10.6|4.6 (8.2)|8.9|1|the resident GROUP BY|210.0 / 130.9|True|
|group_high|31.8|37.6|27.9|54.4|0.0 (32.4)|16.5|0|the resident GROUP BY|55.5 / 189.8|True|
|join_small|12.6|10.2|4.8|3.1|0.3 (13.0)|2.1|1|a key join materialised on the device|198.5 / 85.1|True|
|join_large|103.3|74.0|54.5|4.1|10.1 (103.5)|3.3|2|a key join materialised on the device|374.2 / 302.1|True|
