|微查询|cuberel 稳态 ms|datafusion 稳态 ms|duckdb 稳态 ms|gpudb-force 稳态 ms|Cuberel 设备时间 ms（剖析进程稳态 ms）|gpudb 内核 ms|Cuberel 设备节点|gpudb 路径|首次 Cuberel / gpudb ms|全部正确|
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
|sum|3.5|2.5|1.3|13.0|15.2 (263.0)|12.0|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|191.8 / 97.9|True|
|filter_sum|4.4|4.2|2.4|13.9|14.8 (282.7)|12.6|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|197.6 / 141.7|True|
|group_low|21.7|21.2|15.3|3.7|0.0 (19.8)|2.7|0|the resident GROUP BY|33.2 / 286.0|True|
|group_mid|8.1|9.1|12.9|10.8|4.6 (8.4)|9.1|1|the resident GROUP BY|192.9 / 134.0|True|
|group_high|34.6|39.7|29.1|55.1|0.0 (32.8)|16.7|0|the resident GROUP BY|50.1 / 195.0|True|
|join_small|5.1|9.8|4.8|3.1|0.0 (5.0)|2.1|0|a key join materialised on the device|5.8 / 87.1|True|
|join_large|34.5|76.0|54.8|4.3|0.0 (34.7)|3.3|0|a key join materialised on the device|37.0 / 313.9|True|
