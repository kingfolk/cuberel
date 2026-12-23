//! A raw memory filter can feed a unique inner probe without Arrow selection output.
use super::{Build, CubeHashJoinExec, ProbeState, REQUEST_ROWS};
use crate::datafusion::{CubeExec, exec::execution, fragment::Fragment};
use ::datafusion::{
    common::{JoinType, Result},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::expressions::Column,
    physical_plan::{SendableRecordBatchStream, joins::HashJoinExec},
};
use arrow_array::{RecordBatch, RecordBatchOptions, UInt32Array};
use arrow_schema::Schema;
use futures::TryStreamExt;
use std::sync::Arc;

pub(super) struct Input {
    input: SendableRecordBatchStream,
    held: Option<RecordBatch>,
    fragment: Arc<Fragment>,
    key: usize,
    done: bool,
}

impl Input {
    pub(super) fn try_new(
        join: &HashJoinExec,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<Option<Self>> {
        if *join.join_type() != JoinType::Inner || join.filter().is_some() || join.on().len() != 1 {
            return Ok(None);
        }
        let Some(cube) = join.right().downcast_ref::<CubeExec>() else {
            return Ok(None);
        };
        if context
            .session_config()
            .get_extension::<super::FilterReuse>()
            .is_some_and(|reuse| reuse.matches(cube))
        {
            // Keep the execution-local filtered result shared by semi/anti branches.
            return Ok(None);
        }
        // The pairs of the selected rows take 7 bindings, and their keys I64.
        let executor = &cube.engine.executor;
        if executor.client.properties().hardware.max_bindings < 7
            || !executor.has_type(crate::DataType::I64)
        {
            return Ok(None);
        }
        let Some(key) = join.on()[0].1.downcast_ref::<Column>() else {
            return Ok(None);
        };
        let source = &cube.input;
        if source.fetch().is_some()
            || !source.downcast_ref::<DataSourceExec>().is_some_and(|s| {
                s.data_source()
                    .downcast_ref::<MemorySourceConfig>()
                    .is_some()
            })
            || !cube
                .fragment
                .selected_probe_supported(&source.schema(), key.index())
        {
            return Ok(None);
        }
        Ok(Some(Self {
            input: source.execute(partition, context)?,
            held: None,
            fragment: cube.fragment.clone(),
            key: key.index(),
            done: false,
        }))
    }

    pub(super) async fn step(
        &mut self,
        state: &mut ProbeState,
        build: &Arc<Build>,
    ) -> Result<Option<Vec<RecordBatch>>> {
        let mut sources = Vec::new();
        let mut rows = 0usize;
        let limit = super::super::exec::fit_rows(
            state
                .engine
                .batch_policy
                .map_or(REQUEST_ROWS, |p| REQUEST_ROWS.min(p.max_request_rows())),
            1,
            state.engine.resources.headroom().host_bytes,
            |rows| self.fragment.selected_workspace(rows, 0, true).ok(),
        );
        while !self.done && rows < limit {
            let next = match self.held.take() {
                Some(batch) => Some(batch),
                None => self.input.try_next().await?,
            };
            let Some(batch) = next else {
                self.done = true;
                break;
            };
            if batch.num_rows() == 0 {
                continue;
            }
            if rows != 0 && rows + batch.num_rows() > limit {
                self.held = Some(batch);
                break;
            }
            rows += batch.num_rows();
            sources.push(batch);
        }
        if rows == 0 {
            return Ok(None);
        }
        if let Some(policy) = state.engine.batch_policy {
            policy.check(rows).map_err(execution)?;
        }
        state.observation.input(rows);
        let scratch = self.fragment.selected_workspace(rows, 0, true)?;
        let empty = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)?;
        let worker = build.clone();
        let fragment = self.fragment.clone();
        let key = self.key;
        let observation = state.observation.clone();
        let cache = state.engine.input_cache.clone();
        let (probe, build_rows) = state
            .engine
            .run_retained(
                (empty, sources),
                scratch,
                state.cancellation.0.clone(),
                Some(state.observation.clone()),
                async move |executor, _, sources, lease| {
                    let probe = fragment.selected_probe(
                        executor,
                        sources,
                        key,
                        &worker.table,
                        lease,
                        &observation,
                        cache.as_ref(),
                    );
                    probe.await
                },
            )
            .await?;
        state.observation.add("selected_join_requests", 1);
        let source = state.source.clone();
        let join = source
            .downcast_ref::<HashJoinExec>()
            .expect("hash join source");
        let mut out = Vec::new();
        for start in (0..probe.num_rows()).step_by(state.batch_size) {
            let end = (start + state.batch_size).min(probe.num_rows());
            let b = UInt32Array::from(build_rows[start..end].to_vec());
            let p = UInt32Array::from_iter_values(start as u32..end as u32);
            out.push(CubeHashJoinExec::gather(
                join,
                &state.schema,
                &build.batch,
                &probe.schema(),
                None,
                (Some(&b), Some((&probe, &p))),
                end - start,
            )?);
        }
        state.emit(out)
    }
}

/// Fuse a probe-side global scalar aggregate over the selected inner join.
pub(crate) async fn aggregate(
    plan: Arc<crate::datafusion::global::GlobalPlan>,
    engine: Arc<crate::datafusion::exec::Engine>,
    context: Arc<TaskContext>,
    canceled: Arc<std::sync::atomic::AtomicBool>,
    observation: Arc<crate::datafusion::observation::Observation>,
    states: &mut [crate::AggregateValue],
) -> Result<bool> {
    use crate::datafusion::lineage::{Origin, join_origins};
    use crate::{Aggregate, DataType, ScalarOp, col, prepare};
    use ::datafusion::physical_plan::{
        ExecutionPlanProperties, coalesce_partitions::CoalescePartitionsExec,
    };
    let Some(specs) = plan.selected_specs() else {
        return Ok(false);
    };
    let mut input = plan.input.clone();
    while let Some(coalesce) = input.downcast_ref::<CoalescePartitionsExec>() {
        if input.fetch().is_some() {
            return Ok(false);
        }
        input = coalesce.input().clone();
    }
    let Some(join_exec) = input.downcast_ref::<CubeHashJoinExec>() else {
        return Ok(false);
    };
    let join = join_exec.hash_join();
    if CubeHashJoinExec::partitioned(join) {
        return Ok(false);
    }
    let Some(first) = Input::try_new(join, 0, context.clone())? else {
        return Ok(false);
    };
    let cube = join
        .right()
        .downcast_ref::<CubeExec>()
        .expect("checked source");
    let origins = join_origins(join);
    let mut columns = Vec::new();
    let mut names = std::collections::BTreeMap::new();
    for (field, &column) in plan.device_schema.fields().iter().zip(&plan.columns) {
        if field.data_type() != &arrow_schema::DataType::Int32 {
            return Ok(false);
        }
        let Some(Origin::Right(probe)) = origins.get(column) else {
            return Ok(false);
        };
        let Some(source) = cube.fragment.selected_column(*probe) else {
            return Ok(false);
        };
        let ty = cube.input.schema().field(source).data_type().clone();
        if !matches!(
            ty,
            arrow_schema::DataType::Int32 | arrow_schema::DataType::Date32
        ) {
            return Ok(false);
        }
        let alias = format!("__cuberel_aggregate_{}", columns.len());
        names.insert(field.name().clone(), alias.clone());
        columns.push((source, alias));
    }
    let mut aggregates = Vec::new();
    for (name, aggregate) in specs {
        let rebuilt = if let Some(program) = aggregate.program() {
            if program.output_type() != DataType::I32 || !program.schema().parameters().is_empty() {
                return Ok(false);
            }
            let ScalarOp::Column(id) = program.nodes()[program.root().index()].op() else {
                return Ok(false);
            };
            let Some(alias) = names.get(program.schema().columns()[id.index()].name()) else {
                return Ok(false);
            };
            let program = prepare(
                &col(alias),
                &crate::Schema::new(&[(alias, DataType::I32)], &[]).map_err(execution)?,
            )
            .map_err(execution)?;
            match aggregate {
                Aggregate::Sum(_) => Aggregate::Sum(program),
                Aggregate::Count(_) => Aggregate::Count(program),
                Aggregate::Min(_) => Aggregate::Min(program),
                Aggregate::Max(_) => Aggregate::Max(program),
                Aggregate::CountStar => unreachable!(),
            }
        } else {
            Aggregate::CountStar
        };
        aggregates.push((name, rebuilt));
    }
    let build = join_exec
        .build_future(context.clone(), canceled.clone())
        .await?;
    if !build.table.unique() {
        return Ok(false);
    }
    let count = join.right().output_partitioning().partition_count();
    let mut inputs = vec![first];
    for partition in 1..count {
        let Some(source) = Input::try_new(join, partition, context.clone())? else {
            return Ok(false);
        };
        inputs.push(source);
    }
    let columns = Arc::new(columns);
    let aggregates = Arc::new(aggregates);
    for mut source in inputs {
        while !source.done {
            let mut batches = Vec::new();
            let mut rows = 0usize;
            let limit = engine
                .batch_policy
                .map_or(REQUEST_ROWS, |p| REQUEST_ROWS.min(p.max_request_rows()));
            while !source.done && rows < limit {
                let next = match source.held.take() {
                    Some(b) => Some(b),
                    None => source.input.try_next().await?,
                };
                let Some(batch) = next else {
                    source.done = true;
                    break;
                };
                if batch.num_rows() == 0 {
                    continue;
                }
                if rows != 0 && rows + batch.num_rows() > limit {
                    source.held = Some(batch);
                    break;
                }
                rows += batch.num_rows();
                batches.push(batch);
            }
            if rows == 0 {
                continue;
            }
            if let Some(policy) = engine.batch_policy {
                policy.check(rows).map_err(execution)?;
            }
            observation.input(rows);
            let scratch = source
                .fragment
                .selected_workspace(rows, columns.len(), false)?;
            let empty = RecordBatch::try_new_with_options(
                Arc::new(Schema::empty()),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )
            .map_err(execution)?;
            let fragment = source.fragment.clone();
            let key = source.key;
            let table = build.clone();
            let parameters = plan.parameters.clone();
            let extra = columns.clone();
            let specs = aggregates.clone();
            let cache = engine.input_cache.clone();
            let worker_observation = observation.clone();
            let values = engine
                .run_retained(
                    (empty, batches),
                    scratch,
                    canceled.clone(),
                    Some(observation.clone()),
                    async move |executor, _, batches, lease| {
                        use crate::datafusion::fragment::SelectedOutput;
                        let run = fragment.selected_run(
                            executor,
                            batches,
                            key,
                            &table.table,
                            lease,
                            &worker_observation,
                            cache.as_ref(),
                            &extra,
                            Some((&specs, &parameters)),
                        );
                        match run.await? {
                            SelectedOutput::Aggregates(v) => Ok(v),
                            SelectedOutput::Rows(_, _) => unreachable!(),
                        }
                    },
                )
                .await?;
            crate::datafusion::global::merge(&plan.kinds, states, values)?;
            observation.add("selected_join_aggregate_requests", 1);
        }
    }
    Ok(true)
}
