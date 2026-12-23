"""Write ten million rows shaped like ClickBench's hits table to one Parquet file.

    python3 benchmarks/clickbench/synthetic.py hits.parquet

The columns have ClickBench's names and types; the key counts are about a tenth
of the real 100 million rows (UserID about 600 thousand, URL about 8 million,
SearchPhrase about 340 thousand). Values are skewed, but not like real data:
use it to compare engines on the same file, not as a ClickBench result. Needs
the duckdb package; the output is about 760 MB.
"""
import duckdb,sys
out=sys.argv[1]; n=10_000_000
h=lambda k,m:f"(hash(v*{k}+{k})%{m})::BIGINT"
skew=lambda k,m:f"floor({m}*pow(({h(k,1000003)})/1000003.0,4))::BIGINT"
c=duckdb.connect()
c.execute(f"""COPY (SELECT v+4600000000000000000 AS "WatchID",
 ({h(1,20)}=0)::SMALLINT AS "IsLink", ({h(2,7)}=0)::SMALLINT AS "IsRefresh", ({h(3,200)}=0)::SMALLINT AS "IsDownload",
 ({h(4,14)}=0)::SMALLINT AS "DontCountHits", (CASE WHEN {h(5,160)}=0 THEN {h(6,18)}+1 ELSE 0 END)::SMALLINT AS "AdvEngineID",
 (CASE WHEN {h(7,8)}=0 THEN {h(8,30)} ELSE 0 END)::SMALLINT AS "SearchEngineID", ({h(9,10)}-1)::SMALLINT AS "TraficSourceID",
 ({h(10,20)}*100+{h(11,40)})::SMALLINT AS "ResolutionWidth", {h(12,1900)}::SMALLINT AS "WindowClientWidth", {h(13,1000)}::SMALLINT AS "WindowClientHeight",
 (CASE WHEN {h(14,20)}=0 THEN {h(15,40)} ELSE 0 END)::SMALLINT AS "MobilePhone",
 CASE WHEN {h(16,18)}=0 THEN 'model '||{skew(17,160)} ELSE '' END AS "MobilePhoneModel",
 (CASE WHEN {h(18,130)}=0 THEN 62 ELSE {skew(19,6500)} END)::INTEGER AS "CounterID", ((hash({skew(20,1500000)})%4294967280)::BIGINT-2147483640)::INTEGER AS "ClientIP",
 {skew(21,9000)}::INTEGER AS "RegionID", (hash({skew(22,1700000)})%9000000000000000000)::BIGINT AS "UserID",
 1372636800+{h(23,2678400)} AS "EventTime", (15887+{h(23,2678400)}//86400)::USMALLINT AS "EventDate",
 CASE WHEN {h(24,8)}<>0 THEN '' ELSE 'some search phrase '||{skew(25,600000)} END AS "SearchPhrase",
 'http://'||CASE WHEN {h(26,6000)}=0 THEN 'google.ru/' ELSE 'example'||{skew(27,5000)}||'.ru/' END||'path/of/a/page/number/'||{skew(28,1800000)} AS "URL",
 CASE WHEN {h(29,5)}=0 THEN '' ELSE 'https://www.site'||{skew(30,5000)}||'.com/a/longer/path/'||{skew(31,2000000)} END AS "Referer",
 CASE WHEN {h(32,700)}=0 THEN 'Google ' ELSE 'A page title ' END||'of some length '||{skew(33,900000)} AS "Title",
 (CASE WHEN {h(34,90)}=0 THEN 3594120000172545465 ELSE hash({skew(35,2000000)})%9000000000000000000 END)::BIGINT AS "RefererHash",
 (CASE WHEN {h(36,90)}=0 THEN 2868770270353813622 ELSE hash({skew(28,1800000)})%9000000000000000000 END)::BIGINT AS "URLHash"
 FROM range({n}) t(v)) TO '{out}' (FORMAT parquet, COMPRESSION snappy)""")
print(c.execute(f"SELECT count(*),count(DISTINCT \"UserID\"),count(DISTINCT \"URL\"),count(DISTINCT \"SearchPhrase\") FROM '{out}'").fetchall())
