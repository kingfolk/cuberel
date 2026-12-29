//! Random tables and SQL for `tests/datafusion_fuzz.rs`.
//!
//! Every query has one right answer: no float sums (their order shows), no
//! float extremes (DataFusion's depend on where a NaN comes), no LIMIT without
//! a total order, and no arithmetic that can overflow.
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
    RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use std::{fmt::Write, sync::Arc};

/// SplitMix64: any seed, including zero, gives a good stream.
pub struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn within(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low + 1) as u64) as i64
    }
    /// True once in `n`.
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Int32,
    Int64,
    Decimal,
    Date,
    Text,
    Float,
    Bool,
}

use Kind::{Bool, Date, Decimal, Float, Int32, Int64, Text};

const WORDS: &[&str] = &["", "a", "ab", "abc", "Ab", "zebra", "żółw", "x y", "100%"];

/// The columns of every table. `id` is unique and not NULL.
const COLUMNS: &[(&str, Kind)] = &[
    ("id", Int64),
    ("k", Int32),
    ("j", Int64),
    ("g", Int32),
    ("v", Int64),
    ("m", Decimal),
    ("d", Date),
    ("s", Text),
    ("f", Float),
    ("b", Bool),
];

pub struct Table {
    pub name: &'static str,
    rows: usize,
    partitions: Vec<Vec<RecordBatch>>,
}

impl Table {
    pub fn provider(&self) -> Arc<MemTable> {
        let schema = self.partitions[0][0].schema();
        Arc::new(MemTable::try_new(schema, self.partitions.clone()).unwrap())
    }
}

pub struct Query {
    pub sql: String,
    /// Its rows come in the order the query asks for.
    pub ordered: bool,
}

/// A relation in scope: its alias and columns.
#[derive(Clone)]
struct Relation {
    alias: String,
    columns: Vec<(String, Kind)>,
    rows: usize,
}

pub struct Generator {
    rng: Rng,
    sizes: Vec<(&'static str, usize)>,
    aliases: usize,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed),
            sizes: Vec::new(),
            aliases: 0,
        }
    }

    pub fn tables(&mut self, partitions: usize) -> Vec<Table> {
        let tables: Vec<Table> = ["t0", "t1", "t2"]
            .into_iter()
            .map(|name| {
                let rows = match self.rng.below(24) {
                    0 => 0,
                    1 => 1,
                    2..5 => self.rng.within(2, 60) as usize,
                    5..12 => self.rng.within(60, 700) as usize,
                    _ => self.rng.within(700, 5000) as usize,
                };
                self.table(name, rows, partitions)
            })
            .collect();
        self.sizes = tables.iter().map(|t| (t.name, t.rows)).collect();
        tables
    }

    fn table(&mut self, name: &'static str, rows: usize, partitions: usize) -> Table {
        let n = rows as i64;
        // Sparse, scattered and sorted IDs all occur.
        let stride = *self.rng.pick(&[1, 1, 1, 3, 1000]);
        let mut ids: Vec<i64> = (0..n).map(|i| i * stride - 5).collect();
        if self.rng.one_in(2) {
            for i in (1..ids.len()).rev() {
                ids.swap(i, self.rng.below(i as u64 + 1) as usize);
            }
        }
        let range = |rng: &mut Rng| *rng.pick(&[2, 40, n.max(1), n.max(1) * 3]);
        let keys = range(&mut self.rng);
        let wide = range(&mut self.rng);
        let sorted = self.rng.one_in(4);
        // One run of equal keys, as a hot value in skewed data.
        let skew = self
            .rng
            .one_in(3)
            .then(|| self.rng.below(keys as u64) as i64);
        let mut column = |low: i64, high: i64| -> Vec<Option<i64>> {
            let nulls = *self.rng.pick(&[0, 0, 10, 3]);
            (0..n)
                .map(|_| {
                    let value = self.rng.within(low, high);
                    (nulls == 0 || !self.rng.one_in(nulls)).then_some(value)
                })
                .collect()
        };
        let mut k = column(0, keys - 1);
        if let Some(hot) = skew {
            for value in k.iter_mut().step_by(2) {
                *value = Some(hot);
            }
        }
        let mut j = column(0, wide - 1);
        if sorted {
            k.sort_unstable();
            j.sort_unstable();
        }
        let narrow = |v: Vec<Option<i64>>| -> Vec<Option<i32>> {
            v.into_iter().map(|v| v.map(|v| v as i32)).collect()
        };
        let g = column(-2, 5);
        let v = column(-1000, 1000);
        let m = column(-100_000, 100_000);
        let d = column(8_000, 9_200);
        let s = column(0, WORDS.len() as i64 - 1);
        let f = column(-8, 8);
        let b = column(0, 1);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Int32Array::from(narrow(k))),
            Arc::new(Int64Array::from(j)),
            Arc::new(Int32Array::from(narrow(g))),
            Arc::new(Int64Array::from(v)),
            Arc::new(
                m.into_iter()
                    .map(|v| v.map(i128::from))
                    .collect::<Decimal128Array>()
                    .with_precision_and_scale(12, 2)
                    .unwrap(),
            ),
            Arc::new(Date32Array::from(narrow(d))),
            Arc::new(
                s.into_iter()
                    .map(|v| v.map(|v| WORDS[v as usize]))
                    .collect::<StringArray>(),
            ),
            Arc::new(
                f.into_iter()
                    .map(|v| {
                        v.map(|v| match v {
                            -8 => f64::NAN,
                            8 => f64::INFINITY,
                            7 => -0.0,
                            v => v as f64 / 4.0,
                        })
                    })
                    .collect::<Float64Array>(),
            ),
            Arc::new(
                b.into_iter()
                    .map(|v| v.map(|v| v == 1))
                    .collect::<BooleanArray>(),
            ),
        ];
        let fields: Vec<Field> = COLUMNS
            .iter()
            .zip(&arrays)
            .map(|((name, _), a)| {
                // Declared nullable more often than it holds a NULL.
                let nullable = *name != "id" && (a.null_count() > 0 || self.rng.one_in(2));
                Field::new(*name, a.data_type().clone(), nullable)
            })
            .collect();
        debug_assert!(fields[1].data_type() == &DataType::Int32);
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
        let mut parts = vec![vec![batch.slice(0, 0)]; partitions];
        let (mut start, mut part) = (0, 0);
        let chunk = self.rng.within(1, (n / 3).max(1)) as usize;
        while start < rows {
            let length = chunk.min(rows - start);
            parts[part % partitions].push(batch.slice(start, length));
            start += length;
            part += 1;
        }
        Table {
            name,
            rows,
            partitions: parts,
        }
    }

    fn alias(&mut self) -> String {
        self.aliases += 1;
        format!("r{}", self.aliases)
    }

    /// A recursive query from a few rows of one table, whose levels compute
    /// from the last one or join it with a table. No level has many rows.
    fn recursion(&mut self) -> (String, Relation) {
        let (first, _) = *self.rng.pick(&self.sizes.clone());
        let (second, _) = *self.rng.pick(&self.sizes.clone());
        let (alias, level) = (self.alias(), self.alias());
        let start = Relation {
            alias: self.alias(),
            columns: COLUMNS.iter().map(|(c, k)| (c.to_string(), *k)).collect(),
            rows: 0,
        };
        let joined = Relation {
            alias: self.alias(),
            ..start.clone()
        };
        let columns = [("id", Int64), ("j", Int64), ("k", Int32), ("v", Int64)];
        let columns = columns.into_iter().chain([("s", Text), ("g", Int64)]);
        let own = Relation {
            alias: level.clone(),
            columns: columns.map(|(c, k)| (c.to_string(), k)).collect(),
            rows: 0,
        };
        let (a, b, w) = (&start.alias, &joined.alias, &level);
        let mut from = format!("{first} {a} WHERE {a}.id < {}", self.rng.within(-4, 60));
        if self.rng.one_in(3) {
            let _ = write!(
                from,
                " AND {}",
                self.predicate(std::slice::from_ref(&start), 0)
            );
        }
        // Each with the most levels that keep the rows few.
        let (on, most) = match self.rng.below(8) {
            0 => (None, 40),
            1 => (Some(format!("{b}.k = {w}.k AND {b}.id < 0")), 2),
            2 => (Some(format!("{b}.id < {w}.g - 4")), 3),
            3 => (Some(format!("{b}.id = {w}.id + 1 AND {b}.s <> {w}.s")), 9),
            4 => (Some(format!("{b}.id = {w}.k")), 5),
            _ => (Some(format!("{b}.id = {w}.j")), 5),
        };
        let mut scope = vec![own.clone()];
        let mut term = level.clone();
        let mut next = [
            format!("{w}.id + 1"),
            format!("{w}.j"),
            format!("{w}.k"),
            format!("{w}.v"),
            format!("{w}.s"),
        ];
        if let Some(mut on) = on {
            scope.push(joined.clone());
            if self.rng.one_in(3) {
                let _ = write!(on, " AND {}", self.predicate(&scope, 0));
            }
            term = match self.rng.one_in(2) {
                true => format!("{level} JOIN {second} {b} ON {on}"),
                false => format!("{second} {b} JOIN {level} ON {on}"),
            };
            for (column, (name, _)) in next.iter_mut().zip(&own.columns) {
                if !self.rng.one_in(4) {
                    *column = format!("{b}.{name}");
                }
            }
        }
        let mut levels = format!("{w}.g < {}", self.rng.within(1, most));
        if self.rng.one_in(3) {
            let _ = write!(levels, " AND {}", self.predicate(&scope, 0));
        }
        let union = self.rng.pick(&["UNION ALL", "UNION ALL", "UNION"]);
        let sql = format!(
            "(WITH RECURSIVE {level}(id, j, k, v, s, g) AS (\
             SELECT {a}.id AS id, {a}.j AS j, {a}.k AS k, {a}.v AS v, {a}.s AS s, 0 AS g \
             FROM {from} {union} SELECT {}, {w}.g + 1 FROM {term} WHERE {levels}) \
             SELECT * FROM {level}) {alias}",
            next.join(", ")
        );
        (sql, Relation { alias, ..own })
    }

    /// A base table, an aggregate over one, the first row of each of its
    /// groups, or a recursive query, with a fresh alias.
    fn relation(&mut self) -> (String, Relation) {
        if self.rng.one_in(16) {
            return self.recursion();
        }
        let (table, rows) = *self.rng.pick(&self.sizes.clone());
        let alias = self.alias();
        if !self.rng.one_in(5) {
            let columns = COLUMNS.iter().map(|(c, k)| (c.to_string(), *k)).collect();
            let relation = Relation {
                alias: alias.clone(),
                columns,
                rows,
            };
            return (format!("{table} {alias}"), relation);
        }
        let inner = Relation {
            alias: self.alias(),
            columns: COLUMNS.iter().map(|(c, k)| (c.to_string(), *k)).collect(),
            rows,
        };
        let key = *self.rng.pick(&["k", "j", "g"]);
        let filter = if self.rng.one_in(2) {
            format!(" WHERE {}", self.predicate(std::slice::from_ref(&inner), 1))
        } else {
            String::new()
        };
        let i = &inner.alias;
        if self.rng.one_in(4) {
            let direction = self.rng.pick(&["", " DESC", " NULLS FIRST"]);
            let sql = format!(
                "(SELECT DISTINCT ON ({i}.{key}) {i}.* FROM {table} {i}{filter} \
                 ORDER BY {i}.{key}, {i}.d{direction}, {i}.id) {alias}"
            );
            let relation = Relation {
                alias,
                ..inner.clone()
            };
            return (sql, relation);
        }
        let having = match self.rng.below(4) {
            0 => " HAVING COUNT(*) > 1",
            1 => " HAVING SUM(v) > 0",
            _ => "",
        };
        let sql = format!(
            "(SELECT {i}.{key} AS {key}, SUM({i}.v) AS v, COUNT(*) AS n, MAX({i}.m) AS m \
             FROM {table} {i}{filter} GROUP BY {i}.{key}{having}) {alias}"
        );
        let kind = if key == "j" { Int64 } else { Int32 };
        let columns = vec![
            (key.to_string(), kind),
            ("v".into(), Int64),
            ("n".into(), Int64),
            ("m".into(), Decimal),
        ];
        (
            sql,
            Relation {
                alias,
                columns,
                rows,
            },
        )
    }

    fn column(&mut self, scope: &[Relation], kinds: &[Kind]) -> Option<(String, Kind)> {
        let all: Vec<_> = scope
            .iter()
            .flat_map(|r| {
                r.columns
                    .iter()
                    .filter(|(_, k)| kinds.contains(k))
                    .map(|(c, k)| (format!("{}.{c}", r.alias), *k))
            })
            .collect();
        (!all.is_empty()).then(|| self.rng.pick(&all).clone())
    }

    fn literal(&mut self, kind: Kind) -> String {
        match kind {
            Int32 => self.rng.within(-3, 60).to_string(),
            Int64 => self.rng.within(-1100, 1100).to_string(),
            Decimal => format!("{}.{:02}", self.rng.within(-900, 900), self.rng.below(100)),
            Date => format!(
                "DATE '{}-{:02}-{:02}'",
                self.rng.within(1991, 1995),
                self.rng.within(1, 12),
                self.rng.within(1, 28)
            ),
            Text => format!("'{}'", self.rng.pick(WORDS)),
            Float => format!("{:.2}", self.rng.within(-9, 9) as f64 / 4.0),
            Bool => (*self.rng.pick(&["TRUE", "FALSE"])).into(),
        }
    }

    /// A literal for arithmetic: DataFusion reads `1.50` as a float.
    fn exact(&mut self, kind: Kind) -> String {
        let literal = self.literal(kind);
        match kind {
            Decimal => format!("CAST({literal} AS DECIMAL(12, 2))"),
            _ => literal,
        }
    }

    /// An integer or decimal expression whose value stays small.
    fn number(&mut self, scope: &[Relation], depth: usize) -> String {
        let Some((c, kind)) = self.column(scope, &[Int32, Int64, Decimal]) else {
            return "1".into();
        };
        if depth == 0 {
            return c;
        }
        match self.rng.below(8) {
            0 => format!("({c} + {})", self.exact(kind)),
            1 => format!("({c} * {})", self.rng.within(-3, 5)),
            2 => {
                let other = self.number(scope, depth - 1);
                format!("({c} - {other})")
            }
            3 => {
                let when = self.predicate(scope, depth - 1);
                let other = self.exact(kind);
                format!("CASE WHEN {when} THEN {c} ELSE {other} END")
            }
            4 => {
                let when = self.predicate(scope, depth - 1);
                format!("CASE WHEN {when} THEN {c} END")
            }
            5 => format!("COALESCE({c}, {})", self.exact(kind)),
            6 => format!("NULLIF({c}, {})", self.exact(kind)),
            _ => c,
        }
    }

    fn predicate(&mut self, scope: &[Relation], depth: usize) -> String {
        if depth > 0 && self.rng.one_in(2) {
            let (a, b) = (
                self.predicate(scope, depth - 1),
                self.predicate(scope, depth - 1),
            );
            return match self.rng.below(5) {
                0 | 1 => format!("({a} AND {b})"),
                2 | 3 => format!("({a} OR {b})"),
                _ => format!("NOT ({a})"),
            };
        }
        let kinds = [Int32, Int64, Decimal, Date, Text, Float, Bool];
        let (c, kind) = self.column(scope, &kinds).expect("every relation has keys");
        let op = *self.rng.pick(&["=", "<>", "<>", "<", "<=", ">", ">="]);
        match (self.rng.below(8), kind) {
            (0, _) => format!("{c} IS NULL"),
            (1, _) => format!("{c} IS NOT NULL"),
            (_, Bool) => c,
            (2, _) => {
                let (a, b) = (self.literal(kind), self.literal(kind));
                format!("{c} BETWEEN {a} AND {b}")
            }
            (3, Int32 | Int64 | Text | Date) => {
                let items: Vec<_> = (0..self.rng.within(1, 4))
                    .map(|_| self.literal(kind))
                    .collect();
                let not = if self.rng.one_in(4) { "NOT " } else { "" };
                format!("{c} {not}IN ({})", items.join(", "))
            }
            (4, Text) => format!(
                "{c} LIKE '{}'",
                self.rng.pick(&["a%", "%b%", "%a", "_b%", "%", "100\\%"])
            ),
            (4 | 5, _) => {
                let (other, _) = self.column(scope, &[kind]).expect("this column's kind");
                format!("{c} {op} {other}")
            }
            (6, Int32 | Int64 | Decimal) if depth > 0 => {
                let number = self.number(scope, depth - 1);
                format!("{number} {op} {}", self.literal(Int64))
            }
            (6, Date) => format!(
                "EXTRACT({} FROM {c}) {op} {}",
                self.rng.pick(&["YEAR", "MONTH", "QUARTER", "DAY"]),
                self.rng.pick(&[1, 3, 6, 1993])
            ),
            _ => format!("{c} {op} {}", self.literal(kind)),
        }
    }

    /// `left.x = right.y` between columns of one kind. One side is unique or
    /// the inputs are small, so the output stays bounded.
    fn join_keys(&mut self, left: &[Relation], right: &Relation) -> String {
        let of = |r: &Relation, name: &str| {
            r.columns
                .iter()
                .any(|(c, _)| c == name)
                .then(|| format!("{}.{name}", r.alias))
        };
        let other = self.rng.pick(left).clone();
        let small = other.rows * right.rows <= 40_000;
        let mut pairs = Vec::new();
        // The only key of an aggregate is unique too.
        let unique = |r: &Relation, name: &str| name == "id" || r.columns.len() == 4;
        for a in ["id", "k", "j", "g", "s", "d"] {
            for b in ["id", "k", "j", "g", "s", "d"] {
                let same = a == b || !["s", "d"].iter().any(|t| [a, b].contains(t));
                if let (Some(x), Some(y)) = (of(&other, a), of(right, b))
                    && same
                    && (small || unique(&other, a) || unique(right, b))
                {
                    pairs.push(format!("{x} = {y}"));
                }
            }
        }
        if pairs.is_empty() {
            // Two aggregates on different keys, or none unique: one row.
            let (x, _) = &other.columns[0];
            let (y, _) = &right.columns[0];
            return format!(
                "{}.{x} = {}.{y} AND {}.{y} = 1",
                other.alias, right.alias, right.alias
            );
        }
        let mut on = self.rng.pick(&pairs).clone();
        if self.rng.one_in(5) {
            let _ = write!(on, " AND {}", self.rng.pick(&pairs));
        }
        on
    }

    /// A condition with a subquery over `scope`.
    fn subquery(&mut self, scope: &[Relation]) -> String {
        let (from, inner) = self.relation();
        let filter = if self.rng.one_in(3) {
            String::new()
        } else {
            let predicate = self.predicate(std::slice::from_ref(&inner), 1);
            format!(" AND {predicate}")
        };
        let key = inner.columns[..inner.columns.len().min(4)]
            .iter()
            .filter(|(_, k)| matches!(k, Int32 | Int64))
            .map(|(c, _)| format!("{}.{c}", inner.alias))
            .collect::<Vec<_>>();
        let key = self.rng.pick(&key).clone();
        let (outer, _) = self
            .column(scope, &[Int32, Int64])
            .expect("every relation has keys");
        match self.rng.below(8) {
            0 | 1 => format!("EXISTS (SELECT 1 FROM {from} WHERE {key} = {outer}{filter})"),
            2 => format!("NOT EXISTS (SELECT 1 FROM {from} WHERE {key} = {outer}{filter})"),
            3 => format!("{outer} IN (SELECT {key} FROM {from} WHERE TRUE{filter})"),
            4 => format!("{outer} NOT IN (SELECT {key} FROM {from} WHERE TRUE{filter})"),
            5 => {
                let not = *self.rng.pick(&["NOT ", ""]);
                let (value, _) = self
                    .column(scope, &[Int64])
                    .expect("every relation has values");
                let inner = format!("{}.v", inner.alias);
                format!(
                    "({outer}, {value}) {not}IN (SELECT {key}, {inner} FROM {from} WHERE TRUE{filter})"
                )
            }
            6 => {
                let (value, _) = self
                    .column(scope, &[Int64, Decimal])
                    .expect("every relation has values");
                let inner = format!("{}.v", inner.alias);
                let aggregate = *self.rng.pick(&["AVG", "MIN", "MAX", "SUM"]);
                format!(
                    "{value} < (SELECT {aggregate}({inner}) FROM {from} \
                     WHERE {key} = {outer}{filter})"
                )
            }
            _ => {
                let inner = format!("{}.v", inner.alias);
                let aggregate = *self.rng.pick(&["AVG", "MIN", "MAX"]);
                format!("{outer} > (SELECT {aggregate}({inner}) FROM {from} WHERE TRUE{filter})")
            }
        }
    }

    fn aggregate(&mut self, scope: &[Relation]) -> String {
        let filter = if self.rng.one_in(6) {
            format!(" FILTER (WHERE {})", self.predicate(scope, 0))
        } else {
            String::new()
        };
        let mut end = "";
        let call = match self.rng.below(12) {
            0 | 1 => "COUNT(*)".into(),
            2 => {
                let kinds = [Int32, Int64, Decimal, Date, Text, Float, Bool];
                format!("COUNT({})", self.column(scope, &kinds).unwrap().0)
            }
            3 => {
                let kinds = [Int32, Int64, Text, Date];
                format!("COUNT(DISTINCT {})", self.column(scope, &kinds).unwrap().0)
            }
            4 | 5 => format!("SUM({})", self.number(scope, 2)),
            6 => format!("AVG({})", self.number(scope, 1)),
            // The order of the values is not known, but how many there are.
            7 => match self.column(scope, &[Text]) {
                Some((c, _)) => {
                    end = ")";
                    format!("LENGTH(string_agg({c}, ', ')")
                }
                None => "COUNT(*)".into(),
            },
            // Exact in any order: all are multiples of a quarter.
            8 => match self.column(scope, &[Float]) {
                Some((c, _)) => format!("{}({c})", self.rng.pick(&["SUM", "AVG"])),
                None => "COUNT(*)".into(),
            },
            // The last digits depend on the order. What is added keeps the
            // values away from the middle between two rounded ones.
            9 => {
                let functions = ["STDDEV", "STDDEV_POP", "VAR_SAMP", "VAR_POP"];
                let function = *self.rng.pick(&functions);
                match self.column(scope, &[Int32]) {
                    Some((c, _)) => {
                        end = " + 0.00000123, 4)";
                        format!("ROUND({function}({c})")
                    }
                    None => "COUNT(*)".into(),
                }
            }
            _ => {
                let kinds = [Int32, Int64, Decimal, Date, Text];
                let (c, _) = self.column(scope, &kinds).unwrap();
                format!("{}({c})", self.rng.pick(&["MIN", "MAX"]))
            }
        };
        call + &filter + end
    }

    /// Rows of one table, each joined to at most one other row and ordered by
    /// its ID alone: DataFusion sorts below such joins and counts on them to
    /// keep the order.
    fn ordered_rows(&mut self) -> Query {
        let (table, _) = *self.rng.pick(&self.sizes.clone());
        let first = Relation {
            alias: self.alias(),
            columns: COLUMNS.iter().map(|(c, k)| (c.to_string(), *k)).collect(),
            rows: 0,
        };
        let id = format!("{}.id", first.alias);
        let mut from = format!("{table} {}", first.alias);
        let mut scope = vec![first];
        for _ in 0..self.rng.within(0, 2) {
            let (table, _) = *self.rng.pick(&self.sizes.clone());
            let alias = self.alias();
            let (key, _) = self.column(&scope, &[Int32, Int64]).unwrap();
            let kind = self.rng.pick(&["LEFT JOIN", "LEFT JOIN", "JOIN"]);
            let _ = write!(from, " {kind} {table} {alias} ON {key} = {alias}.id");
            let columns = scope[0].columns.clone();
            scope.push(Relation {
                alias,
                columns,
                rows: 0,
            });
        }
        let mut tail = String::new();
        if self.rng.one_in(2) {
            let _ = write!(tail, " WHERE {}", self.predicate(&scope, 1));
        }
        let mut outputs = vec![id.clone()];
        for _ in 0..self.rng.within(1, 4) {
            outputs.push(self.number(&scope, 0));
        }
        let direction = self.rng.pick(&["", " DESC"]);
        let _ = write!(tail, " ORDER BY {id}{direction}");
        if self.rng.one_in(3) {
            let _ = write!(tail, " LIMIT {}", self.rng.within(1, 200));
        }
        if self.rng.one_in(3) {
            let _ = write!(tail, " OFFSET {}", self.rng.within(1, 1500));
        }
        let outputs: Vec<_> = outputs
            .iter()
            .enumerate()
            .map(|(i, o)| format!("{o} AS c{i}"))
            .collect();
        Query {
            sql: format!("SELECT {} FROM {from}{tail}", outputs.join(", ")),
            ordered: true,
        }
    }

    /// Window functions, next to all columns that they depend on: rows that tie
    /// are equal, so it does not matter which of them comes first. With more
    /// than one function it does, since each may put another one first. So
    /// those that depend on it are ordered by what is unique as well, or, where
    /// that takes many columns, there is only one of them.
    fn windows(&mut self, scope: &[Relation]) -> Vec<String> {
        let kinds = [Int32, Int64, Decimal, Date, Text, Bool];
        let columns = (0..self.rng.within(2, 4)).map(|_| self.column(scope, &kinds).unwrap());
        let mut columns: Vec<_> = columns.collect();
        columns.sort_by(|a, b| a.0.cmp(&b.0));
        columns.dedup();
        let names: Vec<_> = columns.iter().map(|(name, _)| name.clone()).collect();
        let numbers = columns
            .iter()
            .filter(|(_, k)| [Int32, Int64, Decimal].contains(k));
        let numbers: Vec<_> = numbers.map(|(name, _)| name.clone()).collect();
        let by = names[..self.rng.below(names.len() as u64) as usize].join(", ");
        let by = if by.is_empty() {
            by
        } else {
            format!("PARTITION BY {by} ")
        };
        let mut outputs = names.clone();
        let key = |r: &Relation| format!("{}.{}", r.alias, r.columns[0].0);
        let unique = scope.iter().map(key).collect::<Vec<_>>().join(", ");
        let functions = self.rng.within(1, 3);
        let mut depends = false;
        for _ in 0..functions {
            let order = names.iter().map(|name| {
                let direction = self.rng.pick(&["", " DESC", " NULLS FIRST"]);
                format!("{name}{direction}")
            });
            let order = order.collect::<Vec<_>>().join(", ");
            let rows = [self.rng.below(5), self.rng.below(900), self.rng.below(5)];
            let frame = match self.rng.below(8) {
                0 => "ROWS UNBOUNDED PRECEDING".into(),
                1 => format!("ROWS {} PRECEDING", rows[0]),
                2 => format!(
                    "ROWS BETWEEN {} PRECEDING AND {} FOLLOWING",
                    rows[1], rows[2]
                ),
                3 => format!("ROWS BETWEEN CURRENT ROW AND {} FOLLOWING", rows[1]),
                4 => "ROWS BETWEEN 5 PRECEDING AND 2 PRECEDING".into(),
                5 => "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING".into(),
                _ => String::new(),
            };
            let name = self.rng.pick(&names).clone();
            let call = match self.rng.below(12) {
                0 => "row_number()".into(),
                1 => (*self.rng.pick(&["rank()", "dense_rank()"])).into(),
                2 | 3 => format!("{}({name}, {})", self.rng.pick(&["lag", "lead"]), rows[2]),
                4 => "COUNT(*)".into(),
                5 => format!("COUNT({name})"),
                6 | 7 => format!("{}({name})", self.rng.pick(&["MIN", "MAX"])),
                _ if numbers.is_empty() => "COUNT(*)".into(),
                8 => format!("AVG({})", self.rng.pick(&numbers)),
                _ => format!("SUM({})", self.rng.pick(&numbers)),
            };
            let positional = !frame.is_empty() || call.starts_with("row") || call.starts_with('l');
            if positional && depends && scope.len() > 2 {
                continue;
            }
            depends |= positional;
            // The rows that are equal by fewer columns have one result.
            let order = match self.rng.below(3) {
                0 if frame.is_empty() && !call.starts_with(['r', 'l']) => names[0].clone(),
                _ if functions > 1 && positional && scope.len() <= 2 => {
                    format!("{order}, {unique}")
                }
                _ => order,
            };
            outputs.push(format!("{call} OVER ({by}ORDER BY {order} {frame})"));
        }
        outputs
    }

    pub fn query(&mut self) -> Query {
        self.aliases = 0;
        if self.rng.one_in(8) {
            return self.ordered_rows();
        }
        let (mut from, first) = self.relation();
        let mut scope = vec![first];
        for _ in 0..*self.rng.pick(&[0, 0, 1, 1, 1, 2, 2, 3]) {
            let (sql, right) = self.relation();
            let mut on = self.join_keys(&scope, &right);
            let kind = match self.rng.below(10) {
                0 => "LEFT JOIN",
                1 => "RIGHT JOIN",
                2 => "FULL JOIN",
                _ => "JOIN",
            };
            let both: Vec<_> = scope.iter().cloned().chain([right.clone()]).collect();
            if self.rng.one_in(6) {
                let _ = write!(on, " AND {}", self.predicate(&both, 0));
            }
            let _ = write!(from, " {kind} {sql} ON {on}");
            scope = both;
        }
        let mut conditions = Vec::new();
        for _ in 0..*self.rng.pick(&[0, 0, 1, 1, 2]) {
            conditions.push(self.predicate(&scope, 1));
        }
        if self.rng.one_in(3) {
            conditions.push(self.subquery(&scope));
        }
        let mut tail = if conditions.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", conditions.join(" AND "))
        };
        let mut outputs = Vec::new();
        match self.rng.below(6) {
            5 => outputs = self.windows(&scope),
            // Rows.
            0 => {
                for _ in 0..self.rng.within(1, 5) {
                    outputs.push(if self.rng.one_in(2) {
                        self.number(&scope, 1)
                    } else {
                        let kinds = [Int32, Int64, Decimal, Date, Text, Float, Bool];
                        self.column(&scope, &kinds).unwrap().0
                    });
                }
            }
            // One row of aggregates.
            1 => {
                for _ in 0..self.rng.within(1, 4) {
                    outputs.push(self.aggregate(&scope));
                }
            }
            // Groups.
            _ => {
                let mut keys = Vec::new();
                for _ in 0..*self.rng.pick(&[1, 1, 1, 2, 3]) {
                    let kinds = [Int32, Int64, Decimal, Date, Text, Bool];
                    let (c, kind) = self.column(&scope, &kinds).unwrap();
                    keys.push(match kind {
                        Date if self.rng.one_in(2) => format!("EXTRACT(YEAR FROM {c})"),
                        _ => c,
                    });
                }
                keys.sort_unstable();
                keys.dedup();
                let _ = write!(tail, " GROUP BY {}", keys.join(", "));
                if self.rng.one_in(4) {
                    let aggregate = format!("COUNT({})", self.number(&scope, 0));
                    let _ = write!(tail, " HAVING {aggregate} > {}", self.rng.below(4));
                }
                // A key left out of the output is still grouped by.
                if keys.len() > 1 && self.rng.one_in(4) {
                    keys.pop();
                }
                outputs.extend(keys);
                for _ in 0..self.rng.within(0, 3) {
                    outputs.push(self.aggregate(&scope));
                }
            }
        }
        let ordered = self.rng.one_in(4);
        if ordered {
            // Every output in the order: rows that tie are equal.
            let order: Vec<_> = (1..=outputs.len())
                .map(|i| format!("{i}{}", self.rng.pick(&["", " DESC", " NULLS FIRST"])))
                .collect();
            let _ = write!(tail, " ORDER BY {}", order.join(", "));
            if self.rng.one_in(2) {
                let _ = write!(tail, " LIMIT {}", self.rng.within(1, 40));
            }
            if self.rng.one_in(4) {
                let _ = write!(tail, " OFFSET {}", self.rng.within(1, 400));
            }
        }
        let outputs: Vec<_> = outputs
            .iter()
            .enumerate()
            .map(|(i, o)| format!("{o} AS c{i}"))
            .collect();
        Query {
            sql: format!("SELECT {} FROM {from}{tail}", outputs.join(", ")),
            ordered,
        }
    }
}
