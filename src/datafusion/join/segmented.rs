//! Retained build batches with global row IDs and column-wise late materialization.
use super::super::{dictionary, exec::execution};
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchOptions, UInt32Array, new_empty_array, new_null_array,
};
use arrow_schema::{Schema, SchemaRef};
use datafusion::{
    arrow::compute::{concat, interleave},
    common::{
        Result,
        tree_node::{Transformed, TreeNode},
    },
    physical_expr::{PhysicalExpr, expressions::Column},
};
use std::{collections::BTreeMap, sync::Arc};

const ROW_PAGE_SIZE: usize = 4096;

pub(crate) struct SegmentedBatch {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    ends: Vec<usize>,
    rows: usize,
    /// First segment for each 4096-row page, plus the last segment sentinel.
    pages: Vec<usize>,
}

impl SegmentedBatch {
    pub(crate) fn new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Result<Self> {
        let mut ends = Vec::new();
        let mut nonempty = Vec::new();
        let mut rows = 0usize;
        for batch in batches {
            if batch.schema() != schema {
                return Err(execution("join build batch schema changed"));
            }
            rows = rows
                .checked_add(batch.num_rows())
                .ok_or_else(|| execution("join build row count overflow"))?;
            if rows > u32::MAX as usize {
                return Err(execution("join build row IDs exceed U32"));
            }
            if batch.num_rows() != 0 {
                nonempty.push(batch);
                ends.push(rows);
            }
        }
        let mut pages = Vec::with_capacity(rows.div_ceil(ROW_PAGE_SIZE) + 1);
        let mut segment = 0;
        for begin in (0..rows).step_by(ROW_PAGE_SIZE) {
            while ends[segment] <= begin {
                segment += 1;
            }
            pages.push(segment);
        }
        pages.push(nonempty.len().saturating_sub(1));
        Ok(Self {
            schema,
            batches: nonempty,
            ends,
            rows,
            pages,
        })
    }
    pub(crate) fn num_rows(&self) -> usize {
        self.rows
    }
    pub(crate) fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn data_type(&self, column: usize) -> Result<&arrow_schema::DataType> {
        self.schema
            .fields()
            .get(column)
            .map(|f| f.data_type())
            .ok_or_else(|| execution("join build column outside schema"))
    }
    /// Materialize only a demanded key or fused-lookup payload column.
    pub(crate) fn column(&self, column: usize) -> Result<ArrayRef> {
        let ty = self.data_type(column)?;
        match self.batches.as_slice() {
            [] => Ok(new_empty_array(ty)),
            [batch] => Ok(batch.column(column).clone()),
            batches => concat(
                &batches
                    .iter()
                    .map(|b| b.column(column).as_ref())
                    .collect::<Vec<_>>(),
            )
            .map_err(execution),
        }
    }
    /// Map global IDs once for all demanded columns. Only referenced batches
    /// are passed to interleave, so unused string buffers are not retained.
    pub(crate) fn rows(&self, indices: &UInt32Array) -> Result<SegmentRows<'_>> {
        let mut sources = Vec::new();
        let mut source_ids = vec![usize::MAX; self.batches.len() + 1];
        let mut locations = Vec::with_capacity(indices.len());
        for index in indices {
            let (source, local) = match index {
                None => (usize::MAX, 0),
                Some(index) => {
                    let row = index as usize;
                    if row >= self.rows {
                        return Err(execution("join build row outside retained batches"));
                    }
                    let page = row / ROW_PAGE_SIZE;
                    let lo = self.pages[page];
                    let hi = self.pages[page + 1] + 1;
                    let source = lo + self.ends[lo..hi].partition_point(|&end| end <= row);
                    let start = if source == 0 {
                        0
                    } else {
                        self.ends[source - 1]
                    };
                    (source, row - start)
                }
            };
            let key = if source == usize::MAX {
                self.batches.len()
            } else {
                source
            };
            let mut id = source_ids[key];
            if id == usize::MAX {
                id = sources.len();
                sources.push(source);
                source_ids[key] = id;
            }
            locations.push((id, local));
        }
        Ok(SegmentRows {
            batch: self,
            sources,
            locations,
        })
    }
    #[cfg(test)]
    pub(crate) fn take(&self, column: usize, indices: &UInt32Array) -> Result<ArrayRef> {
        self.rows(indices)?.column(column)
    }
    /// Preserve whole-build expression evaluation while concatenating only
    /// referenced input columns. This also preserves volatile/error boundaries.
    pub(crate) fn key_input(
        &self,
        expressions: &[Arc<dyn PhysicalExpr>],
    ) -> Result<(RecordBatch, Vec<Arc<dyn PhysicalExpr>>)> {
        let columns = expressions
            .iter()
            .flat_map(dictionary::columns)
            .collect::<std::collections::BTreeSet<_>>();
        let positions: BTreeMap<_, _> = columns
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        let fields = columns
            .iter()
            .map(|&i| {
                self.schema
                    .fields()
                    .get(i)
                    .cloned()
                    .ok_or_else(|| execution("join key column outside schema"))
            })
            .collect::<Result<Vec<_>>>()?;
        let values = columns
            .iter()
            .map(|&i| self.column(i))
            .collect::<Result<Vec<_>>>()?;
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::new_with_metadata(
                fields,
                self.schema.metadata().clone(),
            )),
            values,
            &RecordBatchOptions::new().with_row_count(Some(self.rows)),
        )
        .map_err(execution)?;
        let rebound = expressions
            .iter()
            .map(|expr| {
                expr.clone()
                    .transform_up(|node| {
                        if let Some(column) = node.downcast_ref::<Column>() {
                            let &index = positions
                                .get(&column.index())
                                .ok_or_else(|| execution("join key column not mapped"))?;
                            return Ok(Transformed::yes(
                                Arc::new(Column::new(column.name(), index))
                                    as Arc<dyn PhysicalExpr>,
                            ));
                        }
                        Ok(Transformed::no(node))
                    })
                    .map(|t| t.data)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((batch, rebound))
    }
}

pub(crate) struct SegmentRows<'a> {
    batch: &'a SegmentedBatch,
    sources: Vec<usize>,
    locations: Vec<(usize, usize)>,
}
impl SegmentRows<'_> {
    pub(crate) fn column(&self, column: usize) -> Result<ArrayRef> {
        let ty = self.batch.data_type(column)?;
        if self.locations.is_empty() {
            return Ok(new_empty_array(ty));
        }
        let arrays = self
            .sources
            .iter()
            .map(|&source| {
                if source == usize::MAX {
                    new_null_array(ty, 1)
                } else {
                    self.batch.batches[source].column(column).clone()
                }
            })
            .collect::<Vec<_>>();
        let values = arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
        interleave(&values, &self.locations).map_err(execution)
    }
}

#[cfg(test)]
#[path = "segmented_tests.rs"]
mod tests;
