//! Normalize a contiguous physical region without moving effects or partitions.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode},
    },
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
        execution_plan::Boundedness, filter::FilterExec, projection::ProjectionExec,
    },
};
use arrow_array::{
    Array, ArrayRef, PrimitiveArray, RecordBatch, RecordBatchOptions,
    cast::AsArray,
    types::{ArrowPrimitiveType, Date32Type, Decimal128Type, Int32Type, Int64Type},
};
use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef};

use super::{
    Unsupported,
    capability::{check_expression_limits, device_type, translate_named, translate_with},
    dictionary::{Dictionary, DictionaryCache, snapshot_arrays},
    range::SourceRanges,
};
use crate::{
    Executor, Expr, ExprId, ExprNode, Field, KernelProgram, Parameters, Pipeline, Schema,
    arrow::ArrowBatch, prepare,
};

const MAX_REGION_NODES: usize = 64;
const MAX_FILTERS: usize = 16;
const MAX_OUTPUTS: usize = 32;

/// Inspect a candidate without device allocations. Normalized expressions use
/// source field positions; programs bind `cN` through their own local schemas.
#[derive(Clone, Debug)]
pub struct FragmentInspection {
    pub physical_nodes: usize,
    pub filter_count: usize,
    pub input_columns: Vec<usize>,
    pub normalized_expressions: Vec<String>,
    pub programs: Vec<KernelProgram>,
    pub boundary: Unsupported,
}

/// Explain the accepted prefix, or return a structured CPU-placement reason.
/// This runs the same translator as execution without uploading or launching.
pub fn inspect_fragment(
    plan: Arc<dyn ExecutionPlan>,
) -> std::result::Result<FragmentInspection, Unsupported> {
    let (region, fragment) = Region::discover(plan)?;
    let ranges = SourceRanges::new(&region.input);
    let programs = fragment
        .roots
        .iter()
        .enumerate()
        .map(|(index, expr)| {
            translate_named(expr, &region.input.schema(), &format!("e{index}"), &|i| {
                ranges.get(i)
            })
            .map(|t| t.program)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(FragmentInspection {
        physical_nodes: region.nodes.len(),
        filter_count: fragment.filter_count,
        input_columns: fragment.input_columns,
        normalized_expressions: fragment.roots.iter().map(ToString::to_string).collect(),
        programs,
        boundary: region.boundary,
    })
}

pub(crate) fn reject(code: &'static str, detail: impl Into<String>) -> Unsupported {
    Unsupported {
        code,
        detail: detail.into(),
    }
}

/// Original nodes, ordered root to leaf, retain DataFusion property semantics.
#[derive(Clone, Debug)]
pub(crate) struct Region {
    pub(crate) nodes: Vec<Arc<dyn ExecutionPlan>>,
    pub(crate) input: Arc<dyn ExecutionPlan>,
    pub(crate) boundary: Unsupported,
}
impl Region {
    pub(crate) fn root(&self) -> &Arc<dyn ExecutionPlan> {
        &self.nodes[0]
    }

    pub(crate) fn rebuild(
        &self,
        mut input: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        for node in self.nodes.iter().rev() {
            input = node.clone().replace_children(
                vec![input],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
        }
        Ok(input)
    }

    /// Try longest prefixes first. A rejected lower node stays outside the region;
    /// no predicate/output is silently discarded when a shape limit is reached.
    pub(crate) fn discover(
        root: Arc<dyn ExecutionPlan>,
    ) -> std::result::Result<(Self, Fragment), Unsupported> {
        Self::discover_with(root, None)
    }

    /// [`discover`](Self::discover), with string predicates over snapshot
    /// string columns evaluated on dictionaries from `strings` (G3).
    pub(crate) fn discover_with(
        root: Arc<dyn ExecutionPlan>,
        strings: Option<&DictionaryCache>,
    ) -> std::result::Result<(Self, Fragment), Unsupported> {
        let mut nodes = Vec::new();
        let mut cursor = root;
        let boundary = loop {
            if nodes.len() == MAX_REGION_NODES {
                break reject("fragment_limit", "64 physical nodes per region");
            }
            if let Some(filter) = cursor.downcast_ref::<FilterExec>() {
                if filter.fetch().is_some() {
                    break reject(
                        "fetch_boundary",
                        "FilterExec fetch retains CPU evaluation boundary",
                    );
                }
                nodes.push(cursor.clone());
                cursor = filter.input().clone();
            } else if let Some(projection) = cursor.downcast_ref::<ProjectionExec>() {
                if !nodes.is_empty() && !projection.expr().iter().all(|e| e.expr.is::<Column>()) {
                    break reject(
                        "computed_projection",
                        "intermediate computations retain their evaluation boundary",
                    );
                }
                nodes.push(cursor.clone());
                cursor = projection.input().clone();
            } else {
                let code = match cursor.name() {
                    "RepartitionExec" | "CoalescePartitionsExec" | "SortPreservingMergeExec" => {
                        "partition_boundary"
                    }
                    "SortExec" | "GlobalLimitExec" | "LocalLimitExec" => "order_limit_boundary",
                    "CubeExec" => "existing_fragment",
                    _ => "cpu_boundary",
                };
                break reject(code, cursor.name());
            }
        };
        let mut failure = boundary.clone();
        for len in (1..=nodes.len()).rev() {
            let region = Self {
                nodes: nodes[..len].to_vec(),
                input: nodes[len - 1].children()[0].clone(),
                boundary: if len == nodes.len() {
                    boundary.clone()
                } else {
                    failure.clone()
                },
            };
            match Fragment::compile(&region, strings) {
                Ok(fragment) => return Ok((region, fragment)),
                Err(reason) => failure = reason,
            }
        }
        Err(failure)
    }
}

/// Rebind physical column positions through pure projection/filter mappings.
/// Operations, overflow flags and operand order are retained by with_new_children.
pub(crate) fn remap(
    expr: &Arc<dyn PhysicalExpr>,
    positions: &[usize],
    local: &ArrowSchema,
    source: &ArrowSchema,
) -> std::result::Result<Arc<dyn PhysicalExpr>, Unsupported> {
    check_expression_limits(expr)?;
    let mapped = expr
        .clone()
        .transform_up(|node| {
            if let Some(column) = node.downcast_ref::<Column>() {
                let index = column.index();
                let old = local.fields().get(index).ok_or_else(|| {
                    ::datafusion::common::DataFusionError::Plan(
                        "column outside local schema".into(),
                    )
                })?;
                if old
                    .metadata()
                    .keys()
                    .any(|k| k.starts_with("ARROW:extension:"))
                {
                    return Err(::datafusion::common::DataFusionError::Plan(
                        "extension column semantics".into(),
                    ));
                }
                let index = *positions.get(index).ok_or_else(|| {
                    ::datafusion::common::DataFusionError::Plan(
                        "column outside projection map".into(),
                    )
                })?;
                let field = source.fields().get(index).ok_or_else(|| {
                    ::datafusion::common::DataFusionError::Plan(
                        "column outside source schema".into(),
                    )
                })?;
                return Ok(Transformed::yes(
                    Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>
                ));
            }
            Ok(Transformed::no(node))
        })
        .map_err(|e| reject("binding", e.to_string()))?
        .data;
    if expr
        .data_type(local)
        .map_err(|e| reject("binding", e.to_string()))?
        != mapped
            .data_type(source)
            .map_err(|e| reject("binding", e.to_string()))?
        || expr
            .nullable(local)
            .map_err(|e| reject("binding", e.to_string()))?
            != mapped
                .nullable(source)
                .map_err(|e| reject("binding", e.to_string()))?
    {
        return Err(reject(
            "semantic_mismatch",
            "field remapping changed type/nullability",
        ));
    }
    Ok(mapped)
}

#[derive(Clone, Debug)]
pub(crate) struct Fragment {
    pipeline: Pipeline,
    parameters: Parameters,
    input_columns: Vec<usize>,
    input_program: KernelProgram,
    input_schema: SchemaRef,
    output_schema: SchemaRef,
    pub(crate) roots: Vec<Arc<dyn PhysicalExpr>>,
    pub(crate) filter_count: usize,
    /// Per output: the source column the host takes at the selected rows, or
    /// `None` for a device projection.
    pub(crate) passthrough: Vec<Option<usize>>,
    /// Input string columns uploaded as dictionary codes, parallel to
    /// `input_columns` (G3).
    dictionaries: Vec<Option<Arc<Dictionary>>>,
    /// Region input columns; [`Self::with_codes`] appends one code column
    /// per dictionary after them.
    source_width: usize,
    /// The region input schema plus the code columns, when there are any.
    coded_schema: Option<SchemaRef>,
}
/// Whether the device has every type the programs compute with.
pub(crate) fn has_types<'a>(
    executor: &Executor,
    programs: impl IntoIterator<Item = &'a KernelProgram>,
) -> std::result::Result<(), Unsupported> {
    let missing = programs.into_iter().find_map(|p| executor.missing_type(p));
    missing.map_or(Ok(()), |ty| {
        Err(reject(
            "device_type",
            format!("{ty:?} is not a type of this device"),
        ))
    })
}
pub(crate) fn too_many_buffers() -> Unsupported {
    reject(
        "device_bindings",
        "a kernel would read more buffers than this device can bind",
    )
}
pub(crate) enum SelectedOutput {
    Rows(RecordBatch, Vec<u32>),
    Aggregates(Vec<crate::AggregateValue>),
}

impl Fragment {
    /// Whether this device can run every expression, whatever the rows hold.
    pub(crate) fn supported_by(&self, executor: &Executor) -> std::result::Result<(), Unsupported> {
        has_types(
            executor,
            self.pipeline.programs().chain([&self.input_program]),
        )?;
        if !self.pipeline.binds_on(executor) {
            return Err(too_many_buffers());
        }
        Ok(())
    }
    fn compile(
        region: &Region,
        strings: Option<&DictionaryCache>,
    ) -> std::result::Result<Self, Unsupported> {
        if region.input.boundedness() != Boundedness::Bounded {
            return Err(reject("unbounded_input", "finite input required"));
        }
        let source = region.input.schema();
        // A string column's dictionary: the snapshot column it carries.
        let resolve = |index: usize| -> Option<Arc<Dictionary>> {
            let arrays = snapshot_arrays(&region.input, index)?;
            strings?
                .get_repetitive(source.fields().get(index)?.data_type(), &arrays)
                .ok()
        };
        let resolve: &dyn Fn(usize) -> Option<Arc<Dictionary>> = &resolve;
        let mut dictionaries: BTreeMap<usize, Arc<Dictionary>> = BTreeMap::new();
        let ranges = SourceRanges::new(&region.input);
        let mut positions: Vec<_> = (0..source.fields().len()).collect();
        let mut predicates = Vec::new();
        let mut outputs = None;
        for (index, node) in region.nodes.iter().enumerate().rev() {
            let local = node.children()[0].schema();
            if let Some(filter) = node.downcast_ref::<FilterExec>() {
                predicates.push(remap(filter.predicate(), &positions, &local, &source)?);
                if let Some(projection) = filter.projection() {
                    positions = projection
                        .iter()
                        .map(|&i| {
                            positions
                                .get(i)
                                .copied()
                                .ok_or_else(|| reject("binding", "invalid filter projection index"))
                        })
                        .collect::<std::result::Result<_, _>>()?;
                }
            } else if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
                if index == 0 {
                    outputs = Some(
                        projection
                            .expr()
                            .iter()
                            .map(|e| remap(&e.expr, &positions, &local, &source))
                            .collect::<std::result::Result<Vec<_>, _>>()?,
                    );
                } else {
                    positions = projection
                        .expr()
                        .iter()
                        .map(|e| {
                            let column = e.expr.downcast_ref::<Column>().ok_or_else(|| {
                                reject("computed_projection", "only pure internal column mappings")
                            })?;
                            positions
                                .get(column.index())
                                .copied()
                                .ok_or_else(|| reject("binding", "invalid projection index"))
                        })
                        .collect::<std::result::Result<_, _>>()?;
                }
            }
        }
        let outputs = outputs.unwrap_or_else(|| {
            positions
                .iter()
                .map(|&i| Arc::new(Column::new(source.field(i).name(), i)) as Arc<dyn PhysicalExpr>)
                .collect()
        });
        if predicates.len() > MAX_FILTERS || outputs.is_empty() || outputs.len() > MAX_OUTPUTS {
            return Err(reject(
                "fragment_limit",
                "at most 16 filters and one to 32 outputs",
            ));
        }
        let filter_count = predicates.len();
        let roots: Vec<_> = predicates.into_iter().chain(outputs).collect();
        let output_schema = region.root().schema();
        let mut pipeline = Pipeline::new();
        let mut parameters = Parameters::new();
        let mut columns = BTreeSet::new();
        let mut first_program = None;
        let mut passthrough = vec![None; roots.len() - filter_count];
        for (index, expr) in roots.iter().enumerate() {
            if index >= filter_count {
                let field = &output_schema.fields()[index - filter_count];
                // Projections export only these Arrow types. Any other output
                // must be a plain input column: the device selects the rows,
                // the host takes them (G1 in docs/experiments/tpch-status.md).
                if !matches!(
                    field.data_type(),
                    arrow_schema::DataType::Int32
                        | arrow_schema::DataType::Float32
                        | arrow_schema::DataType::Boolean
                ) {
                    let column = expr.downcast_ref::<Column>().filter(|_| filter_count > 0);
                    let Some(column) = column else {
                        return Err(reject(
                            "unsupported_type",
                            format!(
                                "fragment output {}{}",
                                field.data_type(),
                                if filter_count > 0 {
                                    " computed"
                                } else {
                                    " without a device filter"
                                }
                            ),
                        ));
                    };
                    if source.field(column.index()).data_type() != field.data_type()
                        || field
                            .metadata()
                            .keys()
                            .any(|k| k.starts_with("ARROW:extension:"))
                    {
                        return Err(reject(
                            "semantic_mismatch",
                            "SQL output field type/extension differs",
                        ));
                    }
                    passthrough[index - filter_count] = Some(column.index());
                    continue;
                }
            }
            let t = translate_with(
                expr,
                &source,
                &format!("e{index}"),
                &|i| ranges.get(i),
                strings.map(|_| resolve),
            )?;
            dictionaries.extend(t.dictionaries.iter().cloned());
            if index >= filter_count {
                let field = &output_schema.fields()[index - filter_count];
                if field.data_type()
                    != &expr
                        .data_type(&source)
                        .map_err(|e| reject("binding", e.to_string()))?
                    || field.is_nullable() != t.program.output_nullable()
                    || field
                        .metadata()
                        .keys()
                        .any(|k| k.starts_with("ARROW:extension:"))
                {
                    return Err(reject(
                        "semantic_mismatch",
                        "SQL output field type/nullability/extension differs",
                    ));
                }
            }
            for (name, value) in t.literal_bindings() {
                parameters = parameters
                    .with(name, *value)
                    .map_err(|e| reject("binding", e.to_string()))?;
            }
            columns.extend(t.input_columns);
            first_program.get_or_insert_with(|| t.program.clone());
            if index < filter_count {
                pipeline = pipeline.filter(t.program);
            } else {
                pipeline = pipeline.project(format!("out{index}"), t.program);
            }
        }
        let input_columns: Vec<_> = columns.into_iter().collect();
        let mut fields = Vec::new();
        let mut own_fields = Vec::new();
        let mut nodes = Vec::new();
        for &index in &input_columns {
            let mut field = source.field(index).clone().with_name(format!("c{index}"));
            if dictionaries.contains_key(&index) {
                // Uploaded as its I32 codes.
                field = field.with_data_type(arrow_schema::DataType::Int32);
            }
            let ty = device_type(field.data_type())?;
            own_fields.push(Field::new(field.name(), ty).with_nullable(field.is_nullable()));
            nodes.push(ExprNode::Column(field.name().clone()));
            fields.push(field);
        }
        let input_program = if nodes.is_empty() {
            first_program.expect("nonempty output")
        } else {
            prepare(
                &Expr::from_nodes(nodes, ExprId::new(0)),
                &Schema::from_fields(&own_fields, &[])
                    .map_err(|e| reject("binding", e.to_string()))?,
            )
            .map_err(|e| reject("binding", e.to_string()))?
        };
        Ok(Self {
            pipeline,
            parameters,
            input_program,
            input_schema: Arc::new(ArrowSchema::new(fields)),
            output_schema: region.root().schema(),
            roots,
            filter_count,
            passthrough,
            dictionaries: input_columns
                .iter()
                .map(|i| dictionaries.get(i).cloned())
                .collect(),
            input_columns,
            source_width: source.fields().len(),
            coded_schema: (!dictionaries.is_empty()).then(|| {
                let mut fields: Vec<_> = source.fields().iter().cloned().collect();
                fields.extend(dictionaries.keys().map(|i| {
                    Arc::new(arrow_schema::Field::new(
                        format!("__cuberel_codes_{i}"),
                        arrow_schema::DataType::Int32,
                        true,
                    ))
                }));
                Arc::new(ArrowSchema::new(fields))
            }),
        })
    }
    /// `batch` (a region input batch) with the dictionary code column of each
    /// dictionary-coded input appended, in input column order. Encoding a
    /// source batch reads its snapshot slice's cached codes; a concatenation
    /// of several batches would be encoded string by string (G3).
    pub(crate) fn with_codes(
        &self,
        batch: RecordBatch,
        observation: &super::observation::Observation,
    ) -> Result<RecordBatch> {
        let Some(schema) = &self.coded_schema else {
            return Ok(batch);
        };
        let mut columns = batch.columns().to_vec();
        for (&i, dictionary) in self.input_columns.iter().zip(&self.dictionaries) {
            if let Some(dictionary) = dictionary {
                let misses = dictionary.misses();
                columns.push(
                    dictionary
                        .encode(batch.column(i))
                        .map_err(super::exec::execution)?,
                );
                observation.add("dictionary_misses", dictionary.misses() - misses);
            }
        }
        RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(super::exec::execution)
    }
    /// Whether the stream gathers input batches into larger requests: only
    /// fragments with pass-through outputs do.
    pub(crate) fn coalesces(&self) -> bool {
        self.passthrough.iter().any(Option::is_some)
    }
    pub(crate) fn outputs(&self) -> usize {
        self.output_schema.fields().len()
    }
    pub(crate) fn workspace(&self, rows: usize) -> Result<u64> {
        super::resources::workspace(rows, self.input_columns.len(), self.outputs())
    }
    /// Coalesce only columns read by device programs. Stable source IDs
    /// let fixed-width outputs gather directly from the original batches.
    /// Other types and null-bearing payloads keep Arrow concat + take.
    pub(crate) fn gather(
        &self,
        batches: Vec<RecordBatch>,
        rows: usize,
    ) -> Result<(RecordBatch, Vec<RecordBatch>)> {
        use ::datafusion::arrow::compute::{concat, concat_batches};
        let first = &batches[0];
        let direct = self.passthrough.iter().flatten().all(|&i| {
            matches!(
                first.column(i).data_type(),
                DataType::Int64 | DataType::Date32 | DataType::Decimal128(..)
            ) && batches.iter().all(|b| b.column(i).null_count() == 0)
        });
        if !direct {
            let input =
                concat_batches(&first.schema(), &batches).map_err(super::exec::execution)?;
            return Ok((input, Vec::new()));
        }
        let columns = self
            .device_indices()
            .map(|i| {
                let parts = batches
                    .iter()
                    .map(|b| b.column(i).as_ref())
                    .collect::<Vec<_>>();
                concat(&parts).map_err(super::exec::execution)
            })
            .collect::<Result<Vec<_>>>()?;
        let input = RecordBatch::try_new_with_options(
            self.input_schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(super::exec::execution)?;
        // Drop predicate-only columns (including string dictionary inputs)
        // before admission. Keep the payload in pass-through output order.
        let payload: Vec<_> = self.passthrough.iter().flatten().copied().collect();
        let sources = batches
            .iter()
            .map(|b| b.project(&payload).map_err(super::exec::execution))
            .collect::<Result<Vec<_>>>()?;
        Ok((input, sources))
    }

    /// Every batch passes through with_codes before gathering or execution.
    fn device_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let mut code = self.source_width;
        self.input_columns
            .iter()
            .zip(&self.dictionaries)
            .map(move |(&i, dictionary)| {
                if dictionary.is_some() {
                    code += 1;
                    code - 1
                } else {
                    i
                }
            })
    }

    fn selected_columns(&self) -> Option<Vec<usize>> {
        self.passthrough
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.or_else(|| {
                    self.roots[self.filter_count + i]
                        .downcast_ref::<Column>()
                        .map(Column::index)
                })
            })
            .collect()
    }

    pub(crate) fn selected_probe_supported(&self, source: &SchemaRef, key: usize) -> bool {
        let Some(columns) = self.selected_columns() else {
            return false;
        };
        self.filter_count == 1
            && self.pipeline.filter_programs().len() == 1
            && self.dictionaries.iter().all(Option::is_none)
            && columns.iter().all(|&i| {
                let f = source.field(i);
                !f.is_nullable()
                    && matches!(
                        f.data_type(),
                        DataType::Int32
                            | DataType::Int64
                            | DataType::Date32
                            | DataType::Decimal128(..)
                    )
            })
            && columns
                .get(key)
                .is_some_and(|&i| source.field(i).data_type() == &DataType::Int64)
    }

    pub(crate) fn selected_workspace(
        &self,
        rows: usize,
        extra: usize,
        row_output: bool,
    ) -> Result<u64> {
        // Each predicate column gets 64 B/row for concat, checked decimal
        // narrowing, validity expansion and staging. 32 B/row covers the
        // extra I64 key plus compact pair export. A row payload is at most
        // 16 B/column, covered by the existing 32 B/column output allowance.
        let inputs = self
            .input_columns
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_add(extra))
            .ok_or_else(|| super::exec::execution("selected workspace extent overflow"))?;
        super::resources::workspace(rows, inputs, if row_output { self.outputs() } else { 0 })
    }

    pub(crate) fn selected_column(&self, output: usize) -> Option<usize> {
        self.selected_columns()?.get(output).copied()
    }

    pub(crate) async fn selected_probe(
        &self,
        executor: &Executor,
        sources: &[RecordBatch],
        key: usize,
        table: &crate::DeviceJoinTable,
        lease: &mut super::resources::RequestLease,
        observation: &super::observation::Observation,
        input_cache: Option<&super::InputCache>,
    ) -> Result<(RecordBatch, Vec<u32>)> {
        let run = self.selected_run(
            executor,
            sources,
            key,
            table,
            lease,
            observation,
            input_cache,
            &[],
            None,
        );
        match run.await? {
            SelectedOutput::Rows(batch, ids) => Ok((batch, ids)),
            SelectedOutput::Aggregates(_) => unreachable!("row probe"),
        }
    }

    /// Filter and probe one raw request before exporting any selected row IDs.
    pub(crate) async fn selected_run(
        &self,
        executor: &Executor,
        sources: &[RecordBatch],
        key: usize,
        table: &crate::DeviceJoinTable,
        lease: &mut super::resources::RequestLease,
        observation: &super::observation::Observation,
        input_cache: Option<&super::InputCache>,
        extra: &[(usize, String)],
        aggregates: Option<(&[(String, crate::Aggregate)], &Parameters)>,
    ) -> Result<SelectedOutput> {
        use crate::{ColumnData, DeviceBatch};
        use ::datafusion::arrow::compute::concat;
        const KEY: &str = "__cuberel_probe_key";
        let rows = sources.iter().map(RecordBatch::num_rows).sum();
        let values = self
            .device_indices()
            .map(|i| {
                concat(
                    &sources
                        .iter()
                        .map(|b| b.column(i).as_ref())
                        .collect::<Vec<_>>(),
                )
                .map_err(super::exec::execution)
            })
            .collect::<Result<Vec<_>>>()?;
        let renamed = RecordBatch::try_new_with_options(
            self.input_schema.clone(),
            values,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(super::exec::execution)?;
        let source_columns = self.selected_columns().expect("checked columns");
        let key_source = source_columns[key];
        let key_array = concat(
            &sources
                .iter()
                .map(|b| b.column(key_source).as_ref())
                .collect::<Vec<_>>(),
        )
        .map_err(super::exec::execution)?;
        let keys = key_array.as_primitive::<Int64Type>().values();
        let extra_arrays = extra
            .iter()
            .map(|(i, _)| {
                concat(
                    &sources
                        .iter()
                        .map(|b| b.column(*i).as_ref())
                        .collect::<Vec<_>>(),
                )
                .map_err(super::exec::execution)
            })
            .collect::<Result<Vec<_>>>()?;
        let adapter = ArrowBatch::try_new_with_mode(
            &self.input_program,
            &renamed,
            executor.input_validity_mode(),
        )
        .map_err(super::exec::execution)?;
        let mut host = adapter
            .as_batch()
            .map_err(super::exec::execution)?
            .with_column(KEY, ColumnData::I64(keys))
            .map_err(super::exec::execution)?;
        for ((_, name), array) in extra.iter().zip(&extra_arrays) {
            let values: &[i32] = match array.data_type() {
                DataType::Int32 => array.as_primitive::<Int32Type>().values(),
                DataType::Date32 => array.as_primitive::<Date32Type>().values(),
                _ => {
                    return Err(super::exec::execution(
                        "unsupported selected aggregate input",
                    ));
                }
            };
            host = host
                .with_column(name, ColumnData::I32(values))
                .map_err(super::exec::execution)?;
        }
        let device_window = crate::profiling::DeviceWindow::begin(&executor.client, rows != 0);
        let descriptor = DeviceBatch::describe(executor, &host).map_err(super::exec::execution)?;
        let estimate = executor
            .estimate_pipeline(&self.pipeline, &descriptor, &self.parameters)
            .map_err(super::exec::execution)?;
        // Additional resident key, first-match plane and export working planes.
        let bytes = estimate
            .device_bytes
            .checked_add(
                (rows as u64)
                    .checked_mul(40 + extra.len() as u64 * 8)
                    .and_then(|n| n.checked_add(4096))
                    .ok_or_else(|| super::exec::execution("selected probe extent overflow"))?,
            )
            .ok_or_else(|| super::exec::execution("selected probe extent overflow"))?;
        lease.device(bytes)?;
        let mut columns = self
            .device_indices()
            .zip(self.input_schema.fields())
            .map(|(i, f)| (i, f.name().clone()))
            .collect::<Vec<_>>();
        columns.push((key_source, KEY.to_owned()));
        columns.extend(extra.iter().cloned());
        let pin =
            input_cache.and_then(|_| super::InputCache::segments(executor, sources, &columns));
        let mut cache = input_cache.map(super::input_cache::WindowCache::new);
        let resident = match (cache.as_mut(), pin) {
            (Some(cache), Some(pin)) => {
                if let Some(resident) = cache.cache().get(&pin.key) {
                    cache.hit(pin.key);
                    observation.add("input_cache_hits", 1);
                    resident
                } else {
                    observation.add("input_cache_misses", 1);
                    let resident = executor.upload(&host).map_err(super::exec::execution)?;
                    cache.miss(pin, resident.clone());
                    resident
                }
            }
            _ => executor.upload(&host).map_err(super::exec::execution)?,
        };
        let predicate = &self.pipeline.filter_programs()[0];
        let selected = executor
            .select_resident(predicate, &resident, &self.parameters)
            .map_err(super::exec::execution)?;
        let pending = table
            .submit_selected_probe(&resident, &[KEY], &selected)
            .map_err(super::exec::execution)?;
        if let Some((aggregates, parameters)) = aggregates {
            let matched = pending
                .matched_selection()
                .map_err(super::exec::execution)?;
            let specs = aggregates
                .iter()
                .map(|(name, a)| (name.as_str(), a.clone()))
                .collect::<Vec<_>>();
            let reduction = executor
                .preflight_aggregates(&resident, true, &specs, parameters)
                .map_err(super::exec::execution)?;
            let mut account = crate::budget::Account::new(
                rows as u64,
                crate::budget::inputs(&resident, Some(&matched)).map_err(super::exec::execution)?,
                1,
            );
            account
                .aggregates(&specs, &reduction)
                .map_err(super::exec::execution)?;
            let mut estimate = account.finish().map_err(super::exec::execution)?;
            // Parent selection, first-match plane and in-flight compaction workspace
            // may remain live beyond the matched selection's retained handles.
            estimate.device_bytes = estimate
                .device_bytes
                .checked_add(rows as u64 * 32 + 4096)
                .ok_or_else(|| super::exec::execution("selected aggregate extent overflow"))?;
            executor
                .budget()
                .check(&estimate)
                .map_err(super::exec::execution)?;
            lease.device(bytes.max(estimate.device_bytes))?;
            let values = executor
                .aggregate_selected(&resident, &matched, &specs, parameters)
                .map_err(super::exec::execution)?
                .materialize_async()
                .await
                .map_err(super::exec::execution)?
                .into_iter()
                .map(|a| a.value)
                .collect();
            if let Some(cache) = cache {
                cache.commit();
            }
            if let Some(window) = device_window {
                window.finish();
            }
            return Ok(SelectedOutput::Aggregates(values));
        }
        let matches = pending
            .materialize_compact_async()
            .await
            .map_err(super::exec::execution)?;
        let values = source_columns
            .iter()
            .map(|&c| take_segments(sources, c, &matches.probe))
            .collect::<Result<Vec<_>>>()?;
        let batch = RecordBatch::try_new_with_options(
            self.output_schema.clone(),
            values,
            &RecordBatchOptions::new().with_row_count(Some(matches.probe.len())),
        )
        .map_err(super::exec::execution)?;
        let batch = lease.output(batch)?;
        if let Some(cache) = cache {
            cache.commit();
        }
        if let Some(window) = device_window {
            window.finish();
        }
        Ok(SelectedOutput::Rows(batch, matches.build))
    }

    /// Dictionary encodings use another identity and remain on the original
    /// path. Primitive source columns are uploaded without a value conversion.
    pub(crate) fn pin_input(
        &self,
        executor: &Executor,
        batches: &[RecordBatch],
    ) -> Option<super::input_cache::Pinned> {
        if self.dictionaries.iter().any(Option::is_some) {
            return None;
        }
        let columns = self
            .device_indices()
            .zip(self.input_schema.fields())
            .map(|(i, field)| (i, field.name().clone()))
            .collect::<Vec<_>>();
        super::InputCache::segments(executor, batches, &columns)
    }

    pub(crate) async fn run(
        &self,
        executor: &Executor,
        input: &RecordBatch,
        sources: &[RecordBatch],
        lease: &mut super::resources::RequestLease,
        observation: &super::observation::Observation,
        late: Option<(SchemaRef, u32)>,
        cached: Option<(super::InputCache, super::input_cache::Pinned)>,
    ) -> Result<RecordBatch> {
        let prepare_timer_trace = crate::trace::scope!("批次准备");
        let prepare_timer = observation.prepare.timer();
        let adapt_timer_trace = crate::trace::scope!("Arrow 适配");
        let adapt_timer = observation.arrow_adapt.timer();
        let error = |e| super::exec::execution(e);
        let renamed = if sources.is_empty() {
            let columns = self
                .device_indices()
                .map(|i| input.column(i).clone())
                .collect();
            RecordBatch::try_new_with_options(
                self.input_schema.clone(),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(input.num_rows())),
            )
            .map_err(error)?
        } else {
            observation.add("segmented_gather_rows", input.num_rows() as u64);
            input.clone()
        };
        let adapter = ArrowBatch::try_new_with_mode(
            &self.input_program,
            &renamed,
            executor.input_validity_mode(),
        )
        .map_err(super::exec::execution)?;
        let host = adapter.as_batch().map_err(super::exec::execution)?;
        drop(adapt_timer);
        drop(adapt_timer_trace);
        let preflight_timer_trace = crate::trace::scope!("资源预检");
        let preflight_timer = observation.resource_preflight.timer();
        // Projection fragments do not use the fused integer-kernel cache.
        let plan = executor
            .prepare_pipeline_host(&self.pipeline, &host, &self.parameters, None)
            .map_err(super::exec::execution)?;
        let estimate = plan.estimate();
        observation.estimate(&estimate);
        executor
            .budget()
            .check(&estimate)
            .map_err(super::exec::execution)?;
        lease.device(estimate.device_bytes)?;
        drop(preflight_timer);
        drop(preflight_timer_trace);
        drop(prepare_timer);
        drop(prepare_timer_trace);
        let device_window =
            crate::profiling::DeviceWindow::begin(&executor.client, input.num_rows() != 0);
        let _execute_timer_trace = crate::trace::scope!("批次执行与导出");
        let _execute_timer = observation.execute_export.timer();
        let submit_timer_trace = crate::trace::scope!(
            "上传与提交（host）",
            "cuberel::Executor::execute_pipeline_host"
        );
        let submit_timer = observation.upload_submit.timer();
        let mut cache = cached
            .as_ref()
            .map(|(cache, _)| super::input_cache::WindowCache::new(cache));
        let result = if let (Some(cache), Some((_, pin))) = (cache.as_mut(), cached) {
            let staged = if let Some(resident) = cache.cache().get(&pin.key) {
                observation.add("input_cache_hits", 1);
                cache.hit(pin.key);
                executor.stage_prepared_resident(resident, plan)
            } else {
                observation.add("input_cache_misses", 1);
                let staged = executor
                    .stage_prepared_host(&host, plan)
                    .map_err(super::exec::execution)?;
                cache.miss(pin, staged.input().clone());
                Ok(staged)
            }
            .map_err(super::exec::execution)?;
            executor.submit_staged_pipeline(&self.pipeline, staged, &self.parameters)
        } else {
            executor.execute_prepared_host(&self.pipeline, &host, &self.parameters, plan)
        }
        .map_err(super::exec::execution)?;
        drop(submit_timer);
        drop(submit_timer_trace);
        observation.fusion(result.graph(), input.num_rows());
        let complete_timer_trace = crate::trace::scope!(
            "完成同步与导出（host）",
            "cuberel::DevicePipeline::materialize_arrow"
        );
        let complete_timer = observation.complete_export.timer();
        let (materialized, indices) = result
            .materialize_arrow_selected()
            .await
            .map_err(super::exec::execution)?;
        let materialized = materialized.projections;
        let result = if self.passthrough.iter().all(Option::is_none) {
            let materialized =
                materialized.ok_or_else(|| super::exec::execution("missing projection"))?;
            let result =
                RecordBatch::try_new(self.output_schema.clone(), materialized.columns().to_vec())
                    .map_err(super::exec::execution)?;
            lease.output(result)?
        } else {
            let indices = indices.ok_or_else(|| super::exec::execution("missing selection"))?;
            let indices = arrow_array::UInt32Array::from(indices);
            let mut device = materialized
                .map(|b| b.columns().to_vec())
                .unwrap_or_default()
                .into_iter();
            // Reuse the same selection buffer for all delayed columns.
            let mut selection: Option<ArrayRef> = None;
            let mut payload = 0;
            let columns = self
                .passthrough
                .iter()
                .enumerate()
                .map(|(c, p)| match p {
                    Some(_)
                        if let Some((_, base)) = &late
                            && matches!(
                                self.output_schema.field(c).data_type(),
                                DataType::Decimal128(..)
                            ) =>
                    {
                        payload += 1;
                        observation.add("late_decimal_candidates", indices.len() as u64);
                        Ok(selection
                            .get_or_insert_with(|| {
                                Arc::new(arrow_array::UInt32Array::from_iter_values(
                                    indices.values().iter().map(|i| *i + *base),
                                ))
                            })
                            .clone())
                    }
                    Some(_) if !sources.is_empty() => {
                        let taken = take_segments(sources, payload, indices.values());
                        payload += 1;
                        taken
                    }
                    Some(i) => ::datafusion::arrow::compute::take(input.column(*i), &indices, None)
                        .map_err(super::exec::execution),
                    None => device
                        .next()
                        .ok_or_else(|| super::exec::execution("missing projection")),
                })
                .collect::<Result<Vec<_>>>()?;
            let result = RecordBatch::try_new_with_options(
                late.map_or_else(|| self.output_schema.clone(), |(schema, _)| schema),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(indices.len())),
            )
            .map_err(super::exec::execution)?;
            // Taken columns are not covered by the per-row workspace estimate
            // (strings, decimals): own their buffers exactly.
            lease.own(result)?
        };
        if let Some(cache) = cache {
            cache.commit();
        }
        drop(complete_timer);
        drop(complete_timer_trace);
        drop(_execute_timer);
        drop(_execute_timer_trace);
        if let Some(window) = device_window {
            window.finish();
        }
        Ok(result)
    }
}

/// The selection is ordered by source row, including across nested filters.
/// Each batch consumes a contiguous range of the IDs, even with empty batches.
fn take_segments(sources: &[RecordBatch], column: usize, ids: &[u32]) -> Result<ArrayRef> {
    fn gather<T: ArrowPrimitiveType>(
        sources: &[RecordBatch],
        column: usize,
        mut ids: &[u32],
    ) -> Result<ArrayRef> {
        let mut values = Vec::with_capacity(ids.len());
        let mut base = 0;
        for batch in sources {
            if ids.is_empty() {
                break;
            }
            let end = base + batch.num_rows() as u32;
            let n = ids.partition_point(|&i| i < end);
            if n != 0 {
                let data = batch.column(column).as_primitive::<T>().values();
                values.extend(ids[..n].iter().map(|&i| data[(i - base) as usize]));
                ids = &ids[n..];
            }
            base = end;
        }
        if !ids.is_empty() {
            return Err(super::exec::execution("selection exceeds source rows"));
        }
        let ty = sources[0].column(column).data_type().clone();
        Ok(Arc::new(
            PrimitiveArray::<T>::new(values.into(), None).with_data_type(ty),
        ))
    }
    match sources[0].column(column).data_type() {
        DataType::Int32 => gather::<Int32Type>(sources, column, ids),
        DataType::Int64 => gather::<Int64Type>(sources, column, ids),
        DataType::Date32 => gather::<Date32Type>(sources, column, ids),
        DataType::Decimal128(..) => gather::<Decimal128Type>(sources, column, ids),
        _ => Err(super::exec::execution("unsupported segmented column")),
    }
}
