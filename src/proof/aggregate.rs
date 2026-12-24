//! Proofs that the kernels of COUNT, SUM, MIN and MAX of integers take every
//! row of a batch once, and join what they find correctly.
//!
//! A lane joins its rows one by one, the lanes of a work group join their
//! states two by two, and other kernels do the same with the states of the work
//! groups. Each goal is one such step, after any others;
//! docs/design/expression-proofs.md puts them together.
use super::{
    I32, I64, LIMIT, Subject, check, client, each,
    kernel::{self, Access, GROUP, Kernel, LANE, Memory, Mutation, POSITION, ROWS, element, index},
    reference::{Nullable, meaning},
    refute, row_inputs, say, schema,
    solver::{Verdict, prove},
    solver_is_there,
    term::{Node, Op, Sort, Term, Terms},
};
use crate::{
    Aggregate, AggregateReductionMode, Arithmetic, Batch, ColumnData, Executor, Expr, Parameters,
    Schema,
    abi::{InputValidity, PhysicalType},
    aggregate::fused::{AggregateKernel, FusedPlan, StateAt},
    col,
    cubecl_abi::with_words,
    param, prepare,
    reduction_kernel::ReductionKind,
};
use cubecl::prelude::Client;

/// What is known of some rows: how many values they have and, if any, their
/// sum in 64 bits, the least or the greatest of them.
#[derive(Clone, Copy)]
struct State {
    count: Term,
    value: Option<Term>,
}

/// Of the rows of both.
fn join(t: &mut Terms, kind: ReductionKind, a: State, b: State) -> State {
    let count = t.op(Op::Add, &[a.count, b.count]);
    let value = a.value.zip(b.value).map(|(x, y)| {
        let both = match kind {
            ReductionKind::SumI64 => t.op(Op::Add, &[x, y]),
            ReductionKind::MinI32 => {
                let less = t.op(Op::SLess, &[y, x]);
                t.select(less, y, x)
            }
            ReductionKind::MaxI32 => {
                let greater = t.op(Op::SLess, &[x, y]);
                t.select(greater, y, x)
            }
            other => panic!("no proofs about {other:?}"),
        };
        let zero = t.word(32, 0);
        let (none, no_other) = (t.equal(a.count, zero), t.equal(b.count, zero));
        let value = t.select(no_other, x, both);
        t.select(none, y, value)
    });
    State { count, value }
}

/// Whether both say the same. The value of no rows says nothing.
fn same(t: &mut Terms, a: State, b: State) -> Term {
    let counts = t.equal(a.count, b.count);
    let Some((x, y)) = a.value.zip(b.value) else {
        assert!(a.value.is_none() && b.value.is_none());
        return counts;
    };
    let zero = t.word(32, 0);
    let (none, values) = (t.equal(a.count, zero), t.equal(x, y));
    let values = t.or(none, values);
    t.and(counts, values)
}

/// Whether a U32 can count the rows of both. It can: a batch has fewer.
fn fits(t: &mut Terms, a: State, b: State) -> Term {
    let sum = t.op(Op::Add, &[a.count, b.count]);
    let wraps = t.op(Op::ULess, &[sum, a.count]);
    t.not(wraps)
}

/// Of one row, or of none if it is not `active`. Without a value, it counts.
fn of_row(t: &mut Terms, kind: ReductionKind, active: Term, value: Option<Nullable>) -> State {
    let counts = value.map_or(active, |v| t.and(active, v.valid));
    let (one, zero) = (t.word(32, 1), t.word(32, 0));
    State {
        count: t.select(counts, one, zero),
        value: match kind {
            ReductionKind::Count => None,
            ReductionKind::SumI64 => {
                Some(t.op(Op::SignExtend(64), &[value.expect("a value").value]))
            }
            _ => Some(value.expect("a value").value),
        },
    }
}

/// The state in these words.
fn of_words(t: &mut Terms, at: &StateAt, mut word: impl FnMut(&mut Terms, usize) -> Term) -> State {
    let count = word(t, at.count);
    let value = at.low.map(|low| {
        let low = word(t, low);
        match at.high {
            Some(high) => {
                let high = word(t, high);
                t.op(Op::Concat, &[high, low])
            }
            None => low,
        }
    });
    State { count, value }
}

/// By name, what is given and what then holds.
struct Goals(Vec<(String, Term, Term)>);

impl Goals {
    /// `goal`, wherever `given` is true.
    fn add(&mut self, t: &mut Terms, name: impl Into<String>, given: Term, goal: Term) {
        let known = |(_, g, known): &(String, Term, Term)| (*g, *known) == (given, goal);
        if goal != t.bool(true) && !self.0.iter().any(known) {
            self.0.push((name.into(), given, goal));
        }
    }
    fn all(self, t: &mut Terms) -> Vec<(String, Term)> {
        let goals = self.0.into_iter();
        goals
            .map(|(name, given, goal)| (name, t.implies(given, goal)))
            .collect()
    }
    /// What needs no solver.
    fn structure(&mut self, t: &mut Terms, name: &str, holds: bool) {
        let (always, holds) = (t.bool(true), t.bool(holds));
        self.add(t, name, always, holds);
    }
}

fn number(t: &mut Terms, value: u32) -> Term {
    t.word(32, value.into())
}

fn constant(t: &Terms, term: Term) -> u32 {
    match t.node(term) {
        &Node::Word(32, value) => value as u32,
        other => panic!("a constant, not {other:?}"),
    }
}

/// Whether the loop has an iteration with this index.
fn iterates(t: &mut Terms, [start, end, step]: [Term; 3], index: Term) -> Term {
    let (before, below) = (
        t.op(Op::ULess, &[index, start]),
        t.op(Op::ULess, &[index, end]),
    );
    let from = t.op(Op::Sub, &[index, start]);
    let (rest, zero) = (t.op(Op::URem, &[from, step]), number(t, 0));
    let (reached, on) = (t.not(before), t.equal(rest, zero));
    let within = t.and(reached, below);
    t.and(within, on)
}

fn uses(t: &Terms, root: Term, variable: Term) -> bool {
    t.needed(&[root]).contains(&variable)
}

/// The only one of `items`.
fn only<T: Clone>(what: &str, items: impl Iterator<Item = T>) -> T {
    let items: Vec<T> = items.collect();
    assert_eq!(items.len(), 1, "one {what}");
    items[0].clone()
}

/// What the lanes do between two barriers, each for itself and one other.
struct Round {
    loads: Vec<Access>,
    stores: Vec<Access>,
}

struct Case {
    name: String,
    predicate: Option<Expr>,
    aggregates: Vec<(ReductionKind, Expr)>,
    schema: Schema,
    validity: InputValidity,
    words: bool,
    /// The lanes of a work group.
    lanes: u32,
    mode: AggregateReductionMode,
    /// Not the kernel that reads the rows but the one that joins states, for
    /// all aggregates or for this one.
    merge: Option<usize>,
}

impl Case {
    /// The kernel that the engine would run.
    fn kernel(&self, client: &Client) -> AggregateKernel {
        let executor = Executor::with_any_cube_size(client.clone(), self.lanes)
            .with_aggregate_reduction_mode(self.mode);
        const ROWS: usize = 3;
        let (small, large, valid) = ([0; ROWS], [0; ROWS], [1; ROWS]);
        let mut batch = Batch::new(ROWS);
        for field in self.schema.columns() {
            let data = match (field.data_type(), field.is_nullable()) {
                (I32, false) => ColumnData::I32(&small),
                (I32, true) => ColumnData::NullableI32 {
                    values: &small,
                    validity: &valid,
                },
                (I64, false) => ColumnData::I64(&large),
                (I64, true) => ColumnData::NullableI64 {
                    values: &large,
                    validity: &valid,
                },
                (other, _) => panic!("no batch with {other}"),
            };
            batch = batch.with_column(field.name(), data).unwrap();
        }
        let mut parameters = Parameters::new();
        for field in self.schema.parameters() {
            parameters = parameters.with(field.name(), 0).unwrap();
        }
        let batch = executor.upload(&batch).unwrap();
        let prepared = |expr| prepare(expr, &self.schema).unwrap();
        let aggregates: Vec<_> = (self.aggregates.iter())
            .map(|(kind, expr)| {
                let program = prepared(expr);
                let aggregate = match kind {
                    ReductionKind::Count => Aggregate::Count(program),
                    ReductionKind::MinI32 => Aggregate::Min(program),
                    ReductionKind::MaxI32 => Aggregate::Max(program),
                    ReductionKind::SumI64 => Aggregate::Sum(program),
                    other => panic!("no proofs about {other:?}"),
                };
                ("aggregate", aggregate)
            })
            .collect();
        let predicate = self.predicate.as_ref().map(prepared);
        let predicate = predicate.as_ref();
        let plan = FusedPlan::prepare(&executor, &batch, predicate, &aggregates, &parameters);
        let plan = plan.unwrap().with_input_validity(self.validity);
        with_words(self.words, || plan.kernel(&executor, self.merge))
    }

    /// What one row adds to each state, whether its predicate fails, and
    /// whether one of its arguments does.
    fn row(&self, t: &mut Terms, of: &AggregateKernel, row: Term) -> (Vec<State>, [Term; 2]) {
        let rows = t.var(ROWS, Sort::Word(32));
        let in_range = t.op(Op::ULess, &[row, rows]);
        if let Some(inputs) = &of.inputs {
            let states = (inputs.iter())
                .map(|at| {
                    let state = of_words(t, at, |t, slot| t.var(&element(slot, 0), Sort::Word(32)));
                    let zero = number(t, 0);
                    State {
                        count: t.select(in_range, state.count, zero),
                        ..state
                    }
                })
                .collect();
            return (states, [t.bool(false); 2]);
        }
        let layout = of.layout.as_ref().expect("inputs");
        let inputs = row_inputs(t, &of.schema, layout, self.words, row);
        let mut active = in_range;
        let mut fails = [t.bool(false); 2];
        if let Some(predicate) = &self.predicate {
            let holds = meaning(t, predicate, &inputs);
            fails[0] = t.and(in_range, holds.overflow);
            active = t.and(active, holds.result.valid);
            active = t.and(active, holds.result.value);
        }
        let mut states = vec![None; of.outputs.len()];
        for ((kind, expr), state) in self.aggregates.iter().zip(&of.entries) {
            let argument = meaning(t, expr, &inputs);
            let failure = t.and(active, argument.overflow);
            fails[1] = t.or(fails[1], failure);
            states[*state] = Some(of_row(t, *kind, active, Some(argument.result)));
        }
        if let Some(state) = of.counts_rows {
            states[state] = Some(of_row(t, ReductionKind::Count, active, None));
        }
        let states = states.into_iter();
        (states.map(|s| s.expect("a meaning")).collect(), fails)
    }
}

impl Subject for Case {
    fn name(&self) -> &str {
        &self.name
    }

    fn goals(
        &self,
        client: &Client,
        t: &mut Terms,
        mutation: Option<Mutation>,
    ) -> (Vec<(String, Term)>, Kernel) {
        let (steps, kernel) = self.steps(client, t, mutation);
        (steps.all(t), kernel)
    }
}

impl Case {
    fn steps(&self, client: &Client, t: &mut Terms, mutation: Option<Mutation>) -> (Goals, Kernel) {
        let of = self.kernel(client);
        let mut goals = Goals(Vec::new());
        let [group, lane, rows] = [GROUP, LANE, ROWS].map(|name| t.var(name, Sort::Word(32)));
        let always = t.bool(true);
        let lanes = number(t, self.lanes);
        let per_group = self.lanes * of.rows_per_lane;
        let rows_of_group = number(t, per_group);

        // The row that a lane reads, in this iteration if it reads some.
        let looped = of.rows_per_lane > 1;
        let offset = t.var(&index(0), Sort::Word(32));
        let place = t.op(Op::Mul, &[group, rows_of_group]);
        let place = t.op(Op::Add, &[place, lane]);
        let (place, row) = if looped {
            let place = t.op(Op::Add, &[place, offset]);
            (place, place)
        } else {
            // By the meaning of the position.
            (place, t.var(POSITION, Sort::Word(32)))
        };
        let kernel = kernel::read(
            t,
            &of.definition,
            of.layout.as_ref(),
            row,
            self.words,
            mutation,
        );

        // Then the parts below are not what they seem.
        let never = t.bool(false);
        if let Some((name, _)) = kernel.defined.iter().find(|(_, goal)| *goal == never) {
            let name = name.clone();
            goals.add(t, name, always, never);
            return (goals, kernel);
        }

        // `BindingLayout::extent` and `ReductionPlan` have checked these.
        let buffers = of.layout.iter().flat_map(|layout| layout.buffers());
        let widest = buffers.map(|b| b.element_type().size_bytes()).max();
        let widest = widest.unwrap_or(4).max(PhysicalType::I32.size_bytes());
        let most = t.word(32, u64::from(u32::MAX) / widest);
        let more = t.op(Op::ULess, &[most, rows]);
        let accepted = t.not(more);
        let groups = number(t, u32::MAX / per_group);
        let a_lane = t.op(Op::ULess, &[lane, lanes]);
        let a_group = t.op(Op::ULess, &[group, groups]);
        let here = t.and(a_lane, a_group);
        let here = t.and(here, accepted);
        let iteration = match looped {
            true => iterates(t, kernel.loops[0].range, offset),
            false => always,
        };
        let here_now = t.and(here, iteration);

        for (name, goal) in &kernel.defined {
            let mut given = here;
            for a_loop in &kernel.loops {
                if uses(t, *goal, a_loop.index) {
                    let iterates = iterates(t, a_loop.range, a_loop.index);
                    given = t.and(given, iterates);
                }
            }
            goals.add(t, name.clone(), given, *goal);
        }
        for a_loop in &kernel.loops {
            let iterates = iterates(t, a_loop.range, a_loop.index);
            let next = t.op(Op::Add, &[a_loop.index, a_loop.range[2]]);
            let goes_on = t.op(Op::ULess, &[a_loop.index, next]);
            goals.add(t, "a loop ends", iterates, goes_on);
        }

        // Every row is in one lane of one work group, once.
        let one = number(t, 1);
        let last = t.op(Op::Sub, &[rows, one]);
        let last_group = t.op(Op::UDiv, &[last, rows_of_group]);
        let planned = t.op(Op::ULess, &[last_group, groups]);
        let planned = t.and(planned, accepted);
        let some_row = t.var("some_row", Sort::Word(32));
        let is_row = t.op(Op::ULess, &[some_row, rows]);
        let its_group = t.op(Op::UDiv, &[some_row, rows_of_group]);
        let its_lane = t.op(Op::URem, &[some_row, lanes]);
        let within = t.op(Op::URem, &[some_row, rows_of_group]);
        let its_offset = t.op(Op::Sub, &[within, its_lane]);
        let mut found = t.equal(place, some_row);
        found = t.and(found, iteration);
        found = t.and(found, a_lane);
        for (variable, value) in [(group, its_group), (lane, its_lane), (offset, its_offset)] {
            found = t.replace(found, variable, value);
        }
        let beyond = t.op(Op::ULess, &[last_group, its_group]);
        let launched = t.not(beyond);
        let found = t.and(found, launched);
        let given = t.and(planned, is_row);
        goals.add(t, "every row has a lane", given, found);
        let mut back = t.bool(true);
        for (variable, value) in [(group, its_group), (lane, its_lane), (offset, its_offset)] {
            if variable != offset || looped {
                let value = t.replace(value, some_row, place);
                let equal = t.equal(value, variable);
                back = t.and(back, equal);
            }
        }
        goals.add(t, "a row has one lane", here_now, back);
        let beyond = t.op(Op::ULess, &[last_group, group]);
        let launched = t.not(beyond);
        let given = t.and(planned, launched);
        goals.add(t, "the work groups", given, a_group);

        // Lanes share their states, join them round by round, and the first
        // one has the result: these are the parts between the barriers.
        let sharing = if looped { 2 } else { 0 };
        let end = kernel.part;
        let in_part = |accesses: &[Access], part: usize| -> Vec<Access> {
            let shared = |a: &&Access| matches!(a.memory, Memory::Shared(_)) && a.part == part;
            accesses.iter().filter(shared).cloned().collect()
        };
        let mut rounds = Vec::new();
        let mut parts = Vec::new();
        if let Some(a_loop) = kernel.loops.get(usize::from(looped)) {
            let ends = (a_loop.part, end) == (sharing + 2, sharing + 4);
            goals.structure(t, "a barrier before and after each round", ends);
            parts.push(a_loop.part);
            let [start, stop, step] = a_loop.range.map(|at| constant(t, at));
            for round in (start..stop).step_by(step as usize) {
                let round = number(t, round);
                let mut of_round = |accesses: &[Access]| -> Vec<Access> {
                    (in_part(accesses, a_loop.part).into_iter())
                        .map(|a| Access {
                            at: t.replace(a.at, a_loop.index, round),
                            value: t.replace(a.value, a_loop.index, round),
                            when: t.replace(a.when, a_loop.index, round),
                            ..a
                        })
                        .collect()
                };
                rounds.push(Round {
                    loads: of_round(&kernel.loads),
                    stores: of_round(&kernel.stores),
                });
            }
        } else {
            for part in sharing + 1..end {
                parts.push(part);
                rounds.push(Round {
                    loads: in_part(&kernel.loads, part),
                    stores: in_part(&kernel.stores, part),
                });
            }
        }
        let others = kernel.loops.len() > usize::from(looped) + 1;
        goals.structure(t, "no other loops", !others);
        let shared = |a: &&Access| matches!(a.memory, Memory::Shared(_));
        let mut loads = kernel.loads.iter().filter(shared);
        let in_order = loads.all(|a| a.part == end || parts.contains(&a.part));
        let mut stores = kernel.stores.iter().filter(shared);
        let in_order = in_order && stores.all(|a| a.part == sharing || parts.contains(&a.part));
        goals.structure(t, "no other use of shared memory", in_order);

        // From the outputs back to the array and the variable of each word.
        let zero = number(t, 0);
        let is_first = t.equal(lane, zero);
        let trace = |t: &mut Terms, goals: &mut Goals, buffer: usize| -> (Memory, Term) {
            let stores = kernel.stores.iter();
            let store = only(
                "store of a result",
                stores.filter(|s| s.memory == Memory::Buffer(buffer)),
            );
            let when = t.equal(store.when, is_first);
            goals.add(t, "who stores a result", here, when);
            let at = t.equal(store.at, group);
            goals.add(t, "where to store a result", store.when, at);
            let loads = kernel.loads.iter();
            let load = only(
                "load of a result",
                loads.filter(|l| l.part == end && l.value == store.value),
            );
            let at = t.equal(load.at, zero);
            goals.add(t, "the first lane has the result", load.when, at);
            let stores = kernel.stores.iter();
            let first = only(
                "store of a lane's state",
                stores.filter(|s| s.memory == load.memory && s.part == sharing),
            );
            goals.structure(t, "every lane shares its state", first.when == always);
            let at = t.equal(first.at, lane);
            goals.add(t, "where to share a state", here, at);
            (load.memory, first.value)
        };
        let traced: Vec<[Option<(Memory, Term)>; 3]> = (of.outputs.iter())
            .map(|at| [Some(at.count), at.low, at.high].map(|b| b.map(|b| trace(t, &mut goals, b))))
            .collect();
        // As if `at` named the words of `traced`.
        let of_traced =
            |t: &mut Terms, number: usize, word: &dyn Fn(Memory, Term) -> Term| -> State {
                let numbered = StateAt {
                    kind: of.outputs[number].kind,
                    count: 0,
                    low: of.outputs[number].low.map(|_| 1),
                    high: of.outputs[number].high.map(|_| 2),
                };
                of_words(t, &numbered, |_, at| {
                    let (memory, value) = traced[number][at].expect("a word");
                    word(memory, value)
                })
            };

        // One row more.
        let (row_states, fails) = self.row(t, &of, row);
        for (number, &added) in row_states.iter().enumerate() {
            let kind = of.outputs[number].kind;
            if !looped {
                let state = of_traced(t, number, &|_, value| value);
                let equal = same(t, state, added);
                goals.add(t, format!("the row in state {number}"), here, equal);
                continue;
            }
            let a_loop = &kernel.loops[0];
            let at = |when: &[Option<Term>], exit: Term| {
                let variable = a_loop.exit.iter().position(|&e| e == Some(exit));
                when[variable.expect("a variable after the loop")].expect("a value")
            };
            let entry = of_traced(t, number, &|_, exit| at(&a_loop.entry, exit));
            let none = t.equal(entry.count, zero);
            goals.add(t, "no row before the first", here, none);
            let before = of_traced(t, number, &|_, exit| at(&a_loop.before, exit));
            let after = of_traced(t, number, &|_, exit| at(&a_loop.after, exit));
            let joined = join(t, kind, before, added);
            let equal = same(t, after, joined);
            let fits = fits(t, before, added);
            let given = t.and(here_now, fits);
            goals.add(t, format!("one row more in state {number}"), given, equal);
        }

        // Before a round, a lane whose number is a multiple of `width` has the
        // state of all lanes up to the next such one.
        let other = t.var("other", Sort::Word(32));
        let is_other = t.op(Op::ULess, &[other, lanes]);
        let equal = t.equal(lane, other);
        let differ = t.not(equal);
        let two_lanes = t.and(is_other, differ);
        let two_lanes = t.and(two_lanes, a_lane);
        let mut width: u32 = 1;
        for (at, round) in rounds.iter().enumerate() {
            let when = only("condition of a round", {
                let mut all: Vec<Term> = round.stores.iter().map(|s| s.when).collect();
                all.dedup();
                all.into_iter()
            });
            let right = only("other lane", {
                let others = round.loads.iter().map(|l| l.at).filter(|&at| at != lane);
                let mut all: Vec<Term> = others.collect();
                all.dedup();
                all.into_iter()
            });
            let by_lane = [when, right].iter().all(|&term| {
                let mut needed = t.needed(&[term]).into_iter();
                needed.all(|n| n == lane || !matches!(t.node(n), Node::Var(..)))
            });
            goals.structure(t, "the lane decides what it does", by_lane);

            let until = |t: &mut Terms, lane: Term, width: u32| {
                let width = number(t, width);
                let next = t.op(Op::Add, &[lane, width]);
                let inside = t.op(Op::ULess, &[next, lanes]);
                t.select(inside, next, lanes)
            };
            let multiple = |t: &mut Terms, lane: Term, width: u32| {
                let width = number(t, width);
                let rest = t.op(Op::URem, &[lane, width]);
                t.equal(rest, zero)
            };
            let (own, all) = (until(t, lane, width), until(t, lane, width * 2));
            let its = until(t, right, width);
            let has = t.select(when, its, own);
            let joins = t.equal(has, all);
            let adjacent = t.equal(right, own);
            let holds = multiple(t, right, width);
            let neighbour = t.and(adjacent, holds);
            let neighbour = t.implies(when, neighbour);
            let goal = t.and(joins, neighbour);
            let stays = multiple(t, lane, width * 2);
            let given = t.and(a_lane, stays);
            goals.add(t, format!("round {at}: which lanes join"), given, goal);

            for access in round.loads.iter().chain(&round.stores) {
                let given = t.and(a_lane, access.when);
                let inside = t.op(Op::ULess, &[access.at, lanes]);
                goals.add(t, format!("round {at}: inside the array"), given, inside);
            }
            for store in &round.stores {
                let given = t.and(a_lane, store.when);
                let own = t.equal(store.at, lane);
                goals.add(t, format!("round {at}: where to store"), given, own);
                let (theirs, stored) = (
                    t.replace(store.when, lane, other),
                    t.replace(store.at, lane, other),
                );
                for access in round.loads.iter().chain(&round.stores) {
                    let both = t.and(access.when, theirs);
                    let equal = t.equal(access.at, stored);
                    let apart = t.not(equal);
                    let no_race = t.implies(both, apart);
                    goals.add(t, format!("round {at}: no race"), two_lanes, no_race);
                }
            }
            for (number, output) in of.outputs.iter().enumerate() {
                let loaded = |own: bool| {
                    move |memory: Memory, _: Term| {
                        let mut loads = round.loads.iter();
                        let load = loads.find(|l| l.memory == memory && (l.at == lane) == own);
                        load.expect("a load of each word").value
                    }
                };
                let mine = of_traced(t, number, &loaded(true));
                let theirs = of_traced(t, number, &loaded(false));
                let stored = of_traced(t, number, &|memory, _| {
                    only(
                        "store of a word",
                        round.stores.iter().filter(|s| s.memory == memory),
                    )
                    .value
                });
                let joined = join(t, output.kind, mine, theirs);
                let equal = same(t, stored, joined);
                let fits = fits(t, mine, theirs);
                let given = t.and(when, fits);
                goals.add(t, format!("round {at}: join state {number}"), given, equal);
            }
            width *= 2;
        }
        goals.structure(t, "enough rounds", width >= self.lanes);

        // A row that fails says so, and no other does.
        let in_range = t.op(Op::ULess, &[row, rows]);
        for ((plane, fails), what) in [of.predicate_error, of.argument_error]
            .into_iter()
            .zip(fails)
            .zip(["the predicate", "an argument"])
        {
            let Some(plane) = plane else {
                let never = t.not(fails);
                goals.add(t, format!("{what} never fails"), here_now, never);
                continue;
            };
            let (mut stored, mut value) = (t.bool(false), zero);
            let mut stores = 0;
            for store in &kernel.stores {
                if store.memory == Memory::Buffer(plane) {
                    let at = t.equal(store.at, row);
                    let given = t.and(here_now, store.when);
                    goals.add(t, format!("where to say that {what} fails"), given, at);
                    stored = t.or(stored, store.when);
                    value = t.select(store.when, store.value, value);
                    stores += 1;
                }
            }
            assert!(stores > 0, "a store of the failures");
            let when = t.equal(stored, in_range);
            goals.add(
                t,
                format!("when to say whether {what} fails"),
                here_now,
                when,
            );
            let flag = t.select(fails, one, zero);
            let equal = t.equal(value, flag);
            let given = t.and(here_now, in_range);
            goals.add(t, format!("whether {what} fails"), given, equal);
        }
        let mut stores = kernel.stores.iter();
        let outputs_only =
            stores.all(|s| !matches!(s.memory, Memory::Buffer(at) if at < of.first_output));
        goals.structure(t, "no store to an input", outputs_only);
        (goals, kernel)
    }
}

/// `lanes` of 4 is what a CPU gets and 64 what a GPU does. Others show that
/// nothing depends on them, not even on a power of two.
const LANES: [u32; 4] = [4, 64, 2, 7];

fn cases() -> Vec<Case> {
    use ReductionKind::{Count, MaxI32, MinI32, SumI64};
    let ints = || {
        schema(
            &[("a", I32), ("B", I32), ("c", I32), ("D", I32)],
            &[("p", I32)],
        )
    };
    let longs = || schema(&[("a", I64), ("B", I64)], &[]);
    let all = |expr: &Expr| -> Vec<(ReductionKind, Expr)> {
        [Count, SumI64, MinI32, MaxI32]
            .map(|kind| (kind, expr.clone()))
            .into()
    };
    let both: Vec<_> = all(&col("a")).into_iter().chain(all(&col("B"))).collect();
    let sum = |expr: Expr| vec![(SumI64, expr)];
    type Set = (
        &'static str,
        Option<Expr>,
        Vec<(ReductionKind, Expr)>,
        Schema,
    );
    let sets: Vec<Set> = vec![
        ("all of a", None, all(&col("a")), ints()),
        ("all of B", None, all(&col("B")), ints()),
        (
            "all of B where a < p",
            Some(col("a").lt(param("p"))),
            all(&col("B")),
            ints(),
        ),
        (
            "all of a where B > D",
            Some(col("B").gt(col("D"))),
            all(&col("a")),
            ints(),
        ),
        ("all of a and B", None, both, ints()),
        (
            "sum(a + B), min(c - a)",
            None,
            vec![(SumI64, col("a") + col("B")), (MinI32, col("c") - col("a"))],
            ints(),
        ),
        (
            "sum(a - c) where a + B > c",
            Some((col("a") + col("B")).gt(col("c"))),
            sum(col("a") - col("c")),
            ints(),
        ),
        (
            "sum(a wrapping + p), max(D) where not B is null",
            Some(!col("B").is_null()),
            vec![
                (SumI64, col("a").wrapping(Arithmetic::Add, param("p"))),
                (MaxI32, col("D")),
            ],
            ints(),
        ),
        // As the engine adds I64: the sums of both words.
        (
            "sum(B) of i64",
            None,
            vec![
                (SumI64, col("B").high_word()),
                (SumI64, col("B").low_word_biased()),
            ],
            longs(),
        ),
        (
            "sum(a) of i64 where a < B",
            Some(col("a").lt(col("B"))),
            vec![
                (SumI64, col("a").high_word()),
                (SumI64, col("a").low_word_biased()),
            ],
            longs(),
        ),
    ];
    let mut cases = Vec::new();
    for mode in [
        AggregateReductionMode::MultiRow,
        AggregateReductionMode::Pairwise,
    ] {
        for lanes in LANES {
            let mut add = |set: &Set, validity, words, merge: Option<usize>| {
                let (name, predicate, aggregates, schema) = set.clone();
                let device = if words { "words" } else { "native" };
                let part = match merge {
                    Some(state) => format!("merge {state}"),
                    None => "rows".into(),
                };
                cases.push(Case {
                    name: format!(
                        "{name} [{mode:?}, {lanes} lanes, {part}, {device}, {validity:?}]"
                    ),
                    predicate,
                    aggregates,
                    schema,
                    validity,
                    words,
                    lanes,
                    mode,
                    merge,
                });
            };
            for (at, set) in sets.iter().enumerate() {
                for validity in [
                    InputValidity::Dense,
                    InputValidity::Bitmap,
                    InputValidity::AllValid,
                ] {
                    for words in [false, true] {
                        // The number of lanes has nothing to do with these.
                        let plain = validity == InputValidity::Dense && !words;
                        if lanes == LANES[0] || ([2, 6].contains(&at) && plain) {
                            add(set, validity, words, None);
                        }
                    }
                }
            }
            // They do not know what the states are of.
            let merges = match mode {
                AggregateReductionMode::MultiRow => 1,
                AggregateReductionMode::Pairwise => sets[0].2.len(),
            };
            for merge in 0..merges {
                add(&sets[0], InputValidity::Dense, false, Some(merge));
            }
            if mode == AggregateReductionMode::MultiRow {
                // States that share a count and others that do not.
                add(&sets[4], InputValidity::Dense, false, Some(0));
            }
        }
    }
    cases
}

#[test]
fn aggregates_take_every_row_once() {
    check("aggregates", cases());
}

/// Otherwise a goal would say nothing.
#[test]
fn what_is_given_can_be() {
    if !solver_is_there("what is given") {
        return;
    }
    let client = client();
    let cases = cases();
    let plain = |case: &&Case| case.validity == InputValidity::Dense && !case.words;
    let cases: Vec<_> = cases.iter().filter(plain).collect();
    let counts = each(&cases, |case| {
        let mut terms = Terms::default();
        let (steps, _) = case.steps(&client, &mut terms, None);
        let mut given: Vec<Term> = steps.0.iter().map(|(_, given, _)| *given).collect();
        given.sort_unstable_by_key(|term| term.0);
        given.dedup();
        for &given in &given {
            let never = terms.not(given);
            let verdict = prove(&terms, never, LIMIT);
            assert!(
                matches!(verdict, Verdict::Refuted(_)),
                "{}: {verdict:?}",
                case.name
            );
        }
        given.len()
    });
    say(&format!(
        "what is given: {} conditions can be",
        counts.iter().sum::<usize>()
    ));
}

/// So the order in which lanes and work groups join states is all the same,
/// and lanes without a row change nothing.
struct Laws(ReductionKind, String);

impl Subject for Laws {
    fn name(&self) -> &str {
        &self.1
    }
    fn goals(
        &self,
        _: &Client,
        t: &mut Terms,
        _: Option<Mutation>,
    ) -> (Vec<(String, Term)>, Kernel) {
        let kind = self.0;
        let [a, b, c, d] = ["a", "b", "c", "d"].map(|name| State {
            count: t.var(&format!("{name}_count"), Sort::Word(32)),
            value: match kind {
                ReductionKind::Count => None,
                ReductionKind::SumI64 => Some(t.var(&format!("{name}_value"), Sort::Word(64))),
                _ => Some(t.var(&format!("{name}_value"), Sort::Word(32))),
            },
        });
        let mut goals = Goals(Vec::new());
        let ab = join(t, kind, a, b);
        let bc = join(t, kind, b, c);
        let (left, right) = (join(t, kind, ab, c), join(t, kind, a, bc));
        let goal = same(t, left, right);
        let (two, three) = (fits(t, a, b), fits(t, ab, c));
        let given = t.and(two, three);
        goals.add(t, "the order of the joins", given, goal);
        let ba = join(t, kind, b, a);
        let goal = same(t, ab, ba);
        goals.add(t, "the order of the states", two, goal);
        let zero = number(t, 0);
        let none = t.equal(b.count, zero);
        let goal = same(t, ab, a);
        goals.add(t, "a state of no rows", none, goal);
        let given = same(t, a, d);
        let given = t.and(given, two);
        let db = join(t, kind, d, b);
        let goal = same(t, ab, db);
        goals.add(t, "states that say the same", given, goal);
        (goals.all(t), Kernel::default())
    }
}

#[test]
fn states_join_in_any_order() {
    use ReductionKind::{Count, MaxI32, MinI32, SumI64};
    let laws = [Count, SumI64, MinI32, MaxI32].map(|kind| Laws(kind, format!("{kind:?}")));
    check("joins", laws.into());
}

/// As for the expressions: every operation of the kernels matters.
#[test]
fn a_wrong_aggregate_is_refuted() {
    if !solver_is_there("wrong aggregates") {
        return;
    }
    let mut cases = cases();
    // Were it a power of two, a lane would never look for one that is not there.
    cases.retain(|case| !case.lanes.is_power_of_two());
    let mut outcomes = refute("wrong aggregates", &cases);
    outcomes.proved.retain(|wrong| {
        // Which of two equal values is the least makes no difference, nor does
        // the sign of a zero to the overflow of a sum.
        let equal = ["cmp.s_less_than", "cmp.s_greater_than"];
        // Where each round has its own operations, only the first of 7 lanes
        // counts after the last one, and only the first round can go too far.
        let round = ["cmp.u_less_than", "math.u_rem", "cube.bool_and"];
        let is = |of: &[&str]| of.iter().any(|name| wrong.contains(&format!(": {name} ")));
        let changes = wrong.split_once(", in ").expect("the goals").1;
        let late = |goal: &str| goal.starts_with("round 1: ") || goal.starts_with("round 2: ");
        !is(&equal) && !(is(&round) && wrong.contains("Pairwise") && changes.split(", ").all(late))
    });
    assert!(outcomes.proved.is_empty(), "{}", outcomes.proved.join("\n"));
    assert!(outcomes.refuted > 500, "only {}", outcomes.refuted);
}
