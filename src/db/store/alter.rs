//! `ALTER TABLE`. Most of it changes only the manifest. A column that is added
//! with a default writes the files anew, since each row then has a value.
use super::{FileId, Layout, Step, Store, Table, read::changed, write::write_file};
use crate::db::statements::refuse_ignored;
use ::datafusion::{
    common::{
        DFSchema, ScalarValue, TableReference, exec_err, not_impl_err, plan_err,
        runtime::SpawnedTask,
    },
    error::{DataFusionError, Result},
    execution::SessionState,
    logical_expr::{DdlStatement, Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder},
    physical_plan::collect,
    sql::sqlparser::ast::{
        AlterColumnOperation, AlterTable, AlterTableOperation, ColumnDef, ColumnOption, Ident,
        RenameTableNameKind,
    },
};
use arrow_array::RecordBatch;
use arrow_schema::{Field, Schema};
use futures::{StreamExt, TryStreamExt, stream};
use std::sync::Arc;

/// How often a statement starts again because another one wrote to the table.
const ATTEMPTS: usize = 10;

/// What becomes of a table.
struct Altered {
    name: String,
    layout: Layout,
    /// Columns whose every row gets a value.
    fills: Vec<(String, ScalarValue)>,
}

impl Store {
    pub(in crate::db) async fn alter(
        self: &Arc<Self>,
        state: &SessionState,
        alter: &AlterTable,
    ) -> Result<Step> {
        self.writable()?;
        if alter.location.is_some() || alter.on_cluster.is_some() || alter.table_type.is_some() {
            return not_impl_err!("{alter}");
        }
        let reference = TableReference::parse_str(&alter.name.to_string());
        let name = self.local(state, &reference).unwrap_or_default().to_owned();
        let _changing = self.changing.lock().await;
        for _ in 0..ATTEMPTS {
            let before = self.current.lock().unwrap().tables.get(&name).cloned();
            let Some(before) = before else {
                if self.exists(&name) {
                    return plan_err!("'{name}' is not a table of the database");
                }
                return match alter.if_exists {
                    true => Ok(Step::Done),
                    false => exec_err!("Table '{reference}' doesn't exist."),
                };
            };
            let mut altered = Altered {
                name: name.clone(),
                layout: before.layout.as_ref().clone(),
                fills: Vec::new(),
            };
            for operation in &alter.operations {
                self.apply(state, operation, &before, &mut altered).await?;
            }
            if self.finish(state, &name, before, altered).await? {
                return Ok(Step::Done);
            }
        }
        exec_err!("other statements keep writing to '{name}'; try again")
    }

    async fn apply(
        &self,
        state: &SessionState,
        operation: &AlterTableOperation,
        before: &Table,
        altered: &mut Altered,
    ) -> Result<()> {
        let rows = before.files.iter().any(|f| f.rows > 0);
        let layout = &mut altered.layout;
        match operation {
            AlterTableOperation::AddColumn {
                if_not_exists,
                column_def,
                column_position: None,
                ..
            } => {
                let (field, default) = column(state, column_def).await?;
                if layout.schema.index_of(field.name()).is_ok() {
                    return match if_not_exists {
                        true => Ok(()),
                        false => plan_err!("there is a column named '{}'", field.name()),
                    };
                }
                if rows {
                    let value = match default {
                        Some(default) => constant(state, default, &field).await?,
                        None => ScalarValue::Null,
                    };
                    if !value.is_null() {
                        altered.fills.push((field.name().clone(), value));
                    } else if !field.is_nullable() {
                        return plan_err!(
                            "column '{}' is NOT NULL and needs a DEFAULT for the rows that the \
                             table has",
                            field.name()
                        );
                    }
                }
                layout
                    .stored
                    .push(layout.free(field.name(), self.numbers(1)));
                layout.defaults.push(text(column_def));
                fields(layout, |fields| fields.push(field));
            }
            AlterTableOperation::DropColumn {
                column_names,
                if_exists,
                drop_behavior: None,
                ..
            } => {
                for name in column_names {
                    let name = normal(state, name);
                    let Ok(at) = layout.schema.index_of(&name) else {
                        if *if_exists {
                            continue;
                        }
                        return plan_err!("there is no column named '{name}'");
                    };
                    if layout.stored.len() == 1 {
                        return plan_err!("'{name}' is the only column of the table");
                    }
                    altered.fills.retain(|(column, _)| *column != name);
                    layout.dropped.insert(layout.stored.remove(at));
                    layout.defaults.remove(at);
                    fields(layout, |fields| drop(fields.remove(at)));
                }
            }
            AlterTableOperation::RenameColumn {
                old_column_name,
                new_column_name,
            } => {
                let (old, new) = (
                    normal(state, old_column_name),
                    normal(state, new_column_name),
                );
                let Ok(at) = layout.schema.index_of(&old) else {
                    return plan_err!("there is no column named '{old}'");
                };
                if layout.schema.index_of(&new).is_ok() {
                    return plan_err!("there is a column named '{new}'");
                }
                for (column, _) in altered.fills.iter_mut().filter(|(c, _)| *c == old) {
                    column.clone_from(&new);
                }
                fields(layout, |fields| {
                    fields[at] = fields[at].clone().with_name(new);
                });
            }
            AlterTableOperation::RenameTable { table_name } => {
                let (RenameTableNameKind::As(new) | RenameTableNameKind::To(new)) = table_name;
                let new = TableReference::parse_str(&new.to_string());
                let Some(new) = self.local(state, &new) else {
                    return plan_err!("a database on disk has one schema, {}", super::SCHEMA);
                };
                altered.name = new.to_owned();
            }
            AlterTableOperation::AlterColumn { column_name, op } => {
                let name = normal(state, column_name);
                let Ok(at) = layout.schema.index_of(&name) else {
                    return plan_err!("there is no column named '{name}'");
                };
                match op {
                    AlterColumnOperation::SetDefault { value } => {
                        let value = value.to_string();
                        let default = state.create_logical_expr(&value, &DFSchema::empty())?;
                        default.cast_to(layout.schema.field(at).data_type(), &DFSchema::empty())?;
                        layout.defaults[at] = Some(value);
                    }
                    AlterColumnOperation::DropDefault => layout.defaults[at] = None,
                    AlterColumnOperation::DropNotNull => fields(layout, |fields| {
                        fields[at] = fields[at].clone().with_nullable(true);
                    }),
                    _ => return not_impl_err!("ALTER COLUMN {column_name} {op}"),
                }
            }
            _ => return not_impl_err!("ALTER TABLE ... {operation}"),
        }
        Ok(())
    }

    /// Commit `altered` in place of `before`; false if that is no longer the
    /// current version.
    async fn finish(
        self: &Arc<Self>,
        state: &SessionState,
        name: &str,
        before: Arc<Table>,
        altered: Altered,
    ) -> Result<bool> {
        let Altered {
            name: new,
            layout,
            fills,
        } = altered;
        let (layout, files) = match fills.is_empty() {
            true => (Arc::new(layout), before.files.clone()),
            false => self.filled(state, &before, layout, fills).await?,
        };
        let id = self.numbers(1);
        let mut current = true;
        self.commit(|version| {
            let now = version.tables.get(name);
            current = now.is_some_and(|now| Arc::ptr_eq(now, &before));
            if !current {
                return Ok(false);
            }
            version.tables.remove(name);
            if version.has(&new) || self.session.lock().unwrap().contains_key(&new) {
                return exec_err!("there is a table or view named '{new}'");
            }
            let table = Table::new(id, layout, files, &self.columns, Some(&before))?;
            version.tables.insert(new, table);
            Ok(true)
        })
        .await?;
        Ok(current)
    }

    /// Copies of the files of `before` in which the columns `fills` have their
    /// values.
    async fn filled(
        self: &Arc<Self>,
        state: &SessionState,
        before: &Table,
        layout: Layout,
        fills: Vec<(String, ScalarValue)>,
    ) -> Result<(Arc<Layout>, Vec<Arc<super::DataFile>>)> {
        let mut nullable = layout.clone();
        // Until they are filled.
        fields(&mut nullable, |fields| {
            for field in fields {
                *field = field.clone().with_nullable(true);
            }
        });
        let (from, to) = (Arc::new(nullable), Arc::new(layout.fresh()));
        let fills: Vec<(usize, ScalarValue)> = fills
            .into_iter()
            .map(|(name, value)| Ok((to.schema.index_of(&name)?, value)))
            .collect::<Result<_>>()?;
        let fills = Arc::new(fills);
        let context = state.task_ctx();
        let first = self.numbers(before.files.len() as u64);
        let copies = before
            .files
            .iter()
            .cloned()
            .zip(first..)
            .map(|(file, revision)| {
                let (store, from, to) = (self.clone(), from.clone(), to.clone());
                let (fills, context) = (fills.clone(), context.clone());
                async move {
                    let number = file.id.number;
                    let schema = to.schema.clone();
                    let rows = changed(file, from, to.schema.clone(), move |_, batch| {
                        let mut arrays = batch.columns().to_vec();
                        for (at, value) in fills.iter() {
                            arrays[*at] = value.to_array_of_size(batch.num_rows())?;
                        }
                        Ok(RecordBatch::try_new(schema.clone(), arrays)?)
                    });
                    let copy = store.file(FileId { number, revision });
                    let write = SpawnedTask::spawn(async move {
                        write_file(copy, &to, rows, false, &context).await
                    });
                    write
                        .join()
                        .await
                        .map_err(|e| DataFusionError::External(Box::new(e)))?
                }
            });
        let threads = state.config().target_partitions();
        let copies: Vec<_> = stream::iter(copies).buffered(threads).try_collect().await?;
        Ok((to, copies.into_iter().flatten().collect()))
    }
}

/// An identifier as the planner reads it.
fn normal(state: &SessionState, name: &Ident) -> String {
    let normalize = state.config_options().sql_parser.enable_ident_normalization;
    match name.quote_style.is_none() && normalize {
        true => name.value.to_ascii_lowercase(),
        false => name.value.clone(),
    }
}

/// The expression of the DEFAULT of `column`, as written.
pub(in crate::db) fn text(column: &ColumnDef) -> Option<String> {
    column
        .options
        .iter()
        .find_map(|option| match &option.option {
            ColumnOption::Default(default) => Some(default.to_string()),
            _ => None,
        })
}

/// Replace the schema of `layout`.
fn fields(layout: &mut Layout, change: impl FnOnce(&mut Vec<Field>)) {
    let old = layout.schema.fields().iter();
    let mut fields: Vec<Field> = old.map(|f| f.as_ref().clone()).collect();
    change(&mut fields);
    layout.schema = Arc::new(Schema::new(fields));
}

/// A column as CREATE TABLE makes it, and its default.
async fn column(state: &SessionState, column: &ColumnDef) -> Result<(Field, Option<Expr>)> {
    let sql = format!("CREATE TABLE t ({column})");
    let dialect = state.config_options().sql_parser.dialect;
    let statement = state.sql_to_statement(&sql, &dialect)?;
    refuse_ignored(&statement)?;
    let plan = state.statement_to_plan(statement).await?;
    let LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(create)) = plan else {
        return plan_err!("unknown column definition: {column}");
    };
    let field = create.input.schema().field(0).as_ref().clone();
    let default = create.column_defaults.into_iter().next();
    Ok((field, default.map(|(_, default)| default)))
}

/// The value of `default`, which is the same for all rows.
async fn constant(state: &SessionState, default: Expr, field: &Field) -> Result<ScalarValue> {
    if default.is_volatile() {
        return not_impl_err!(
            "a DEFAULT that differs between rows, for the rows that the table has; add the column \
             without it, then use UPDATE and ALTER COLUMN {} SET DEFAULT",
            field.name()
        );
    }
    let default = default.cast_to(field.data_type(), &DFSchema::empty())?;
    let plan = LogicalPlanBuilder::empty(true)
        .project([default])?
        .build()?;
    let plan = state.create_physical_plan(&plan).await?;
    let rows = collect(plan, state.task_ctx()).await?;
    let Some(batch) = rows.iter().find(|batch| batch.num_rows() == 1) else {
        return plan_err!("the DEFAULT of '{}' has no value", field.name());
    };
    ScalarValue::try_from_array(batch.column(0), 0)
}
