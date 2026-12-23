"""The package as a user sees it."""

import datetime
import decimal
import signal
import subprocess
import sys
import threading
import time

import cuberel
import pytest

ENDLESS = (
    "SELECT COUNT(*) FROM generate_series(1, 1000000) a(x), "
    "generate_series(1, 1000000) b(y) WHERE (x * y) % 7 < 3"
)


@pytest.fixture
def db():
    return cuberel.connect(device="cpu", threads=2, memory_limit="512MB")


def test_first_steps(tmp_path):
    file = tmp_path / "t.parquet"
    db = cuberel.connect()
    db.sql(f"COPY (SELECT * FROM generate_series(1, 1000) t(n)) TO '{file}'")
    assert db.sql(f"SELECT count(*), sum(n) FROM '{file}'").fetchall() == [(1000, 500500)]
    name, reason = db.device
    assert name in ("cpu", "metal") and reason
    assert cuberel.sql("SELECT 1 AS x").fetchall() == [(1,)]
    cuberel.sql("CREATE TABLE shared AS SELECT 2 AS x")
    assert cuberel.sql("SELECT x FROM shared").fetchall() == [(2,)]


def test_python_values(db):
    row = db.sql(
        """SELECT 1, 1.5, 'ä', true, NULL, CAST('1.10' AS DECIMAL(5, 2)),
                  DATE '2024-02-29', TIMESTAMP '1969-12-31T23:59:59.5',
                  TIMESTAMPTZ '2024-02-29T12:00:00+02:00', TIME '01:02:03',
                  [1, NULL], named_struct('a', 1, 'b', 'x'), X'00ff',
                  arrow_cast('d', 'Dictionary(Int32, Utf8)'),
                  INTERVAL '1 day', CAST(18446744073709551615 AS BIGINT UNSIGNED)"""
    ).fetchall()[0]
    utc = datetime.timezone.utc
    assert row[:8] == (
        1,
        1.5,
        "ä",
        True,
        None,
        decimal.Decimal("1.10"),
        datetime.date(2024, 2, 29),
        datetime.datetime(1969, 12, 31, 23, 59, 59, 500000),
    )
    assert row[8] == datetime.datetime(2024, 2, 29, 10, tzinfo=utc)
    assert row[8].utcoffset() is not None
    assert row[9:14] == (
        datetime.time(1, 2, 3),
        [1, None],
        {"a": 1, "b": "x"},
        b"\x00\xff",
        "d",
    )
    assert "1 day" in row[14]
    assert row[15] == 2**64 - 1


def test_time_zones(db):
    at = datetime.datetime(2024, 2, 29, 10, tzinfo=datetime.timezone.utc)
    query = "SELECT TIMESTAMPTZ '2024-02-29T12:00:00+02:00'"
    for zone, hours in (("Europe/Berlin", 1), ("-03:30", -3.5)):
        db.sql(f"SET datafusion.execution.time_zone = '{zone}'")
        found = db.sql(query).fetchall()[0][0]
        assert found == at
        assert found.utcoffset() == datetime.timedelta(hours=hours)


def test_parameters(db):
    when = datetime.datetime(2024, 1, 2, 3, 4, 5, 6)
    zone = datetime.timezone(datetime.timedelta(hours=2))
    values = [7, 0.5, "x' OR 1=1", None, False, b"\x01", when.date(), when]
    columns = ", ".join(f"${i + 1}" for i in range(len(values)))
    assert db.sql(f"SELECT {columns}", values).fetchall() == [tuple(values)]
    aware = when.replace(tzinfo=zone)
    assert db.sql("SELECT $at", {"at": aware}).fetchall() == [(aware,)]
    db.sql("CREATE TABLE t AS SELECT CAST('1.10' AS DECIMAL(5, 2)) AS d")
    found = db.sql("SELECT count(*) FROM t WHERE d = $1", [decimal.Decimal("1.10")])
    assert found.fetchall() == [(1,)]
    with pytest.raises(TypeError):
        db.sql("SELECT $1", [object()])
    with pytest.raises(TypeError):
        db.sql("SELECT $1", "a")
    with pytest.raises(cuberel.UserError):
        db.sql("SELECT $1 + $2", [1])


def test_results_are_read_once(db):
    rows = db.sql("SELECT * FROM generate_series(1, 100000) t(n)")
    assert rows.columns == ["n"]
    shown = repr(rows)
    assert "| 20 " in shown and "| 21 " not in shown and "first 20 rows" in shown
    # Looking does not read them.
    assert repr(rows) == shown
    assert len(rows.fetchall()) == 100000
    assert rows.fetchall() == []
    assert "| 1 |" in repr(db.sql("SELECT 1 AS x"))


def test_pyarrow(db):
    pyarrow = pytest.importorskip("pyarrow")
    table = pyarrow.table({"a": range(100000), "s": ["x", None] * 50000})
    db.register("t", table)
    got = db.sql("SELECT a, s FROM t ORDER BY a").arrow()
    assert got.column("a").to_pylist() == list(range(100000))
    assert got.column("s").null_count == 50000
    reader = pyarrow.RecordBatchReader.from_stream(db.sql("SELECT sum(a) AS n FROM t"))
    assert reader.read_all().to_pydict() == {"n": [4999950000]}
    # A batch, another result, no rows, and a table in place of another.
    db.register("t", table.to_batches()[0])
    assert db.sql("SELECT count(*) FROM t").fetchall() == [(100000,)]
    db.register("t", db.sql("SELECT 5 AS a"))
    assert db.sql("SELECT a FROM t").fetchall() == [(5,)]
    db.register("t", table.slice(0, 0))
    assert db.sql("SELECT count(*) FROM t").fetchall() == [(0,)]
    empty = db.sql("SELECT a, s FROM t").arrow()
    assert (empty.num_rows, empty.column_names) == (0, ["a", "s"])
    with pytest.raises(TypeError, match="list"):
        db.register("t", [1, 2])


def test_on_disk(tmp_path):
    place = tmp_path / "my.db"
    db = cuberel.connect(place, device="cpu")
    db.register("data", db.sql("SELECT 1 AS a"))
    db.sql("CREATE TABLE t AS SELECT * FROM data")
    with pytest.raises(cuberel.UserError, match="open elsewhere"):
        cuberel.connect(str(place))
    del db
    db = cuberel.connect(str(place), read_only=True, device="cpu")
    assert db.sql("SELECT * FROM t").fetchall() == [(1,)]
    with pytest.raises(cuberel.UserError, match="read-only"):
        db.sql("DROP TABLE t")
    with pytest.raises(cuberel.UserError):
        cuberel.connect(read_only=True)


def test_pandas(db):
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    db.register("t", pandas.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "x"]}))
    got = db.sql("SELECT s, sum(a) AS n FROM t GROUP BY s ORDER BY s").df()
    assert list(got["n"]) == [4, 2]


def test_polars(db):
    polars = pytest.importorskip("polars")
    db.register("t", polars.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "x"]}))
    got = db.sql("SELECT s, sum(a) AS n FROM t GROUP BY s ORDER BY s").pl()
    assert got.to_dict(as_series=False) == {"s": ["x", "y"], "n": [4, 2]}


def test_changes(tmp_path):
    for db in (cuberel.connect(), cuberel.connect(tmp_path / "my.db")):
        db.sql("CREATE TABLE t (a INT, b INT DEFAULT 5)")
        db.sql("INSERT INTO t (a) VALUES (1), (2), (3)")
        db.sql("UPDATE t SET b = a * 10 WHERE a IN (SELECT 2)")
        db.sql("DELETE FROM t WHERE a = $1", [3])
        assert db.sql("SELECT * FROM t ORDER BY a").fetchall() == [(1, 5), (2, 20)]
        with pytest.raises(cuberel.UserError, match="out of range for Int64"):
            db.sql("SELECT sum(a + 9223372036854775800) FROM t").fetchall()


def test_errors(db):
    with pytest.raises(cuberel.UserError, match="missing"):
        db.sql("SELECT * FROM missing")
    rows = db.sql("SELECT 1 / x AS y FROM (VALUES (0)) t(x)")
    with pytest.raises(cuberel.Error, match="[Dd]ivide by zero"):
        rows.fetchall()
    tight = cuberel.connect(device="cpu", memory_limit=1 << 20)
    with pytest.raises(cuberel.ResourceError):
        tight.sql(
            "SELECT array_agg(v || 'some more text') FROM generate_series(1, 1000000) t(v)"
        ).fetchall()
    slow = cuberel.connect(device="cpu", timeout=0.2)
    with pytest.raises(cuberel.ResourceError, match="time limit"):
        slow.sql(ENDLESS).fetchall()
    for wrong in ({"memory_limit": "lots"}, {"device": "tpu"}, {"timeout": -1}):
        with pytest.raises(ValueError):
            cuberel.connect(**wrong)


def test_other_threads_run_meanwhile(db):
    ticks = []
    stop = threading.Event()

    def tick():
        while not stop.wait(0.01):
            ticks.append(time.monotonic())

    thread = threading.Thread(target=tick)
    thread.start()
    timer = threading.Timer(1, db.interrupt)
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        db.sql(ENDLESS).fetchall()
    stop.set()
    thread.join()
    assert len(ticks) > 20
    assert db.sql("SELECT 1").fetchall() == [(1,)]


@pytest.mark.skipif(sys.platform == "win32", reason="signals")
def test_ctrl_c():
    code = (
        "import cuberel, time\n"
        "db = cuberel.connect(device='cpu')\n"
        "print('ready', flush=True)\n"
        "try:\n"
        f"    db.sql({ENDLESS!r}).fetchall()\n"
        "except KeyboardInterrupt:\n"
        "    print(db.sql('SELECT 42').fetchall())\n"
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline() == "ready\n"
    time.sleep(1)
    child.send_signal(signal.SIGINT)
    out, _ = child.communicate(timeout=20)
    assert out == "[(42,)]\n"
