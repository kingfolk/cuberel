# Deferral depth (no input cache, Q1 SF1, warm median of the last 7 of 8 runs, two processes each)

Temporary `XDEPTH` knob capping the uploads a stream defers (not in the patch).

| max deferred uploads | ms |
|---:|---|
| 1 | 39.2 / 41.1 |
| 2 | 40.0 / 40.3 |
| 4 | 37.3 / 37.0 |
| 8 | 35.7 / 35.4 |
| 64 (patch) | 31.1 / 31.6 |

Parent (no deferral): 35.5 ms warm median in the screening. A full
`DeviceGroupTable::complete` waits for every pending batch (CubeCL's
`sync_buffers` is a whole-stream barrier), so a capped depth stalls the
pipeline each time the cap is reached.
