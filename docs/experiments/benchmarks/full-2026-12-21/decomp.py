import json, math, statistics as st, sys, pathlib
O = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent
def load(name):
    out = {}
    for l in open(O / f"{name}.jsonl"):
        r = json.loads(l)
        out[(r["engine"], r["query"])] = r
    return out
def g(xs): return math.exp(sum(map(math.log, xs)) / len(xs))
for suite, scales in (("tpch", ("sf10", "sf1")), ("ssb", ("sf10", "sf1")), ("cb", ("",))):
    for sf in scales:
        tag = f"{suite}-{sf}" if sf else suite
        m, h = load(f"{tag}-metal"), load(f"{tag}-host")
        qs = sorted({q for (e, q) in m if e == "cuberel"})
        rows = []
        for q in qs:
            df = st.mean([m[("datafusion", q)]["resident_ms"], h[("datafusion", q)]["resident_ms"]])
            rows.append((q, m[("duckdb", q)]["resident_ms"], df, h[("cuberel", q)]["resident_ms"],
                         m[("cuberel", q)]["resident_ms"], len(m[("cuberel", q)]["device_nodes"])))
        def report(rs, label):
            dd, df, ho, me = (g([r[i] for r in rs]) for i in (1, 2, 3, 4))
            print(f"{label:22} n={len(rs):2}  DF/host(CPU侧)={df/ho:5.2f}  host/metal(GPU)={ho/me:5.2f}  "
                  f"metal/DuckDB={me/dd:5.2f}  host/DuckDB={ho/dd:5.2f}  "
                  f"sum duck={sum(r[1] for r in rs):.0f} host={sum(r[3] for r in rs):.0f} metal={sum(r[4] for r in rs):.0f}")
        report(rows, tag)
        if suite == "ssb":
            report([r for r in rows if r[0] != 11], tag + " 无Q4.1")
        dev = [r for r in rows if r[5]]
        if dev:
            for r in dev: print(f"   device q{r[0]}: host {r[3]:.1f} metal {r[4]:.1f} nodes {m[('cuberel', r[0])]['device_nodes']}")
