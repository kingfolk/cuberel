|微查询|cuberel 稳态 ms|datafusion 稳态 ms|duckdb 稳态 ms|gpudb-force 稳态 ms|Cuberel 设备时间 ms（剖析进程稳态 ms）|gpudb 内核 ms|Cuberel 设备节点|gpudb 路径|首次 Cuberel / gpudb ms|全部正确|
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
|sum|30.9|20.4|9.8|28.7|139.5 (2699.0)|26.5|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|378.7 / 540.6|True|
|filter_sum|37.1|32.5|16.3|34.3|152.9 (2812.9)|31.9|1|the global masked aggregate — no GROUP BY, one pass, one row, with DuckDB evaluating the expressions over its aggregates|458.1 / 670.0|True|
|group_low|23.1|151.0|136.0|19.4|10.9 (29.7)|18.5|1|the resident GROUP BY|1182.3 / 2596.2|True|
|group_mid|68.4|386.8|405.0|279.9|58.1 (74.2)|265.7|1|the resident GROUP BY|452.2 / 1608.4|True|
|group_high|595.3|813.0|309.5|547.2|0.0 (541.8)|170.4|0|the resident GROUP BY|848.5 / 1866.5|True|
|join_small|205.3|190.0|121.7|7.2|4.0 (210.0)|6.0|1|a key join materialised on the device|427.5 / 500.9|True|
|join_large|1134.2|1026.5|549.6|29.1|96.8 (1138.8)|28.1|2|a key join materialised on the device|2116.7 / 3015.8|True|
