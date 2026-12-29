//! A database in a directory: Parquet files and a manifest that names them.
//!
//! ```text
//! manifest.json     the tables and views of the last committed version
//! data/N.parquet    rows of one table; a file never changes once written
//! data/N-R.parquet  the same rows after an UPDATE or DELETE, in place of N
//! lock              held by the process that has the database open
//! ```
//!
//! # Commits
//!
//! Each statement that writes commits once:
//!
//! 1. Its rows go to new files in `data`, which are then synced.
//! 2. The next manifest goes to `manifest.json.new`, which is then synced.
//! 3. A rename puts it in place of `manifest.json`. This is the commit.
//! 4. The directory is synced, and only then does the statement succeed.
//!
//! A crash before step 3 leaves the old version and perhaps files that no
//! manifest names; [`Store::open`] removes those.
//!
//! # Versions
//!
//! A [`Table`] is immutable: a commit replaces it. A statement finds all its
//! tables while it holds the gate that a commit closes, so it sees one
//! version. Plans keep the files they read: a file that no version needs goes
//! with the last plan that does.
//!
//! # Formats
//!
//! A manifest says which format it has. It is the lowest that can express the
//! version: [`FORMAT_1`] knows neither `N-R` files nor columns with defaults or
//! with other names in the files ([`Layout`]).
mod alter;
mod change;
mod layout;
mod read;
#[cfg(test)]
mod tests;
mod write;

use super::{Error, Result, change::Editable, statements::plan};
use crate::datafusion::{ColumnCache, ParquetTable, holding, unmarked};
use ::datafusion::{
    arrow::ipc::{reader::StreamReader, writer::StreamWriter},
    catalog::{SchemaProvider, Session, TableProvider},
    common::{
        Column, DFSchema, DataFusionError, SchemaExt, TableReference, exec_datafusion_err,
        exec_err, not_impl_err, plan_err,
    },
    config::ConfigOptions,
    datasource::{
        ViewTable,
        listing::ListingTableUrl,
        physical_plan::{FileGroup, FileScanConfig},
        provider_as_source,
        source::DataSourceExec,
        source_as_provider,
    },
    error::Result as DfResult,
    execution::SessionState,
    logical_expr::{
        CreateMemoryTable, CreateView, DdlStatement, DmlStatement, Expr, ExprSchemable,
        LogicalPlan, TableProviderFilterPushDown, TableType, WriteOp, dml::InsertOp,
    },
    optimizer::analyzer::{Analyzer, type_coercion::TypeCoercion},
    parquet::{
        arrow::ArrowWriter,
        basic::{Compression, ZstdLevel},
        file::properties::WriterProperties,
    },
    physical_expr::{PhysicalExpr, expressions::Column as Place},
    physical_plan::{ExecutionPlan, empty::EmptyExec, projection::ProjectionExec},
    prelude::SessionContext,
    sql::{parser::Statement, sqlparser},
};
use arrow_schema::{Schema, SchemaRef};
use base64::{Engine, prelude::BASE64_STANDARD};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt, fs,
    io::{self, ErrorKind as Io, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tokio::sync::{RwLock, RwLockReadGuard};

/// The format of 0.1.0's first databases.
const FORMAT_1: u64 = 1;
/// The newest one. A higher one is refused.
const FORMAT: u64 = 2;
const MANIFEST: &str = "manifest.json";
const NEXT_MANIFEST: &str = "manifest.json.new";
const DATA: &str = "data";
const LOCK: &str = "lock";
const CATALOG: &str = "datafusion";
const SCHEMA: &str = "public";

/// This many small files at the end of a table become one.
const MERGE_FILES: usize = if cfg!(test) { 4 } else { 32 };
/// Files are small as long as together they fit this.
const MERGE_ROWS: u64 = 1 << 20;
const MERGE_BYTES: u64 = 64 << 20;

pub(super) use alter::text as default_text;
use change::Files;
use layout::Layout;
use write::{GROUP_ROWS, Insertion, WriteExec};

/// A place where a crash must do no harm. Tests crash here.
#[cfg(not(test))]
fn step() {}
#[cfg(test)]
use tests::step;

/// The name of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FileId {
    /// Its place among the files of its table.
    number: u64,
    /// Not zero for a file that took the place of another one. No two files
    /// have the same.
    revision: u64,
}

impl FileId {
    fn new(number: u64) -> Self {
        Self {
            number,
            revision: 0,
        }
    }

    /// Scans read files in the order of their names, which has to be that of
    /// their numbers. A table has one file of each number.
    fn name(self) -> String {
        let Self { number, revision } = self;
        match revision {
            0 => format!("{number:010}.parquet"),
            _ => format!("{number:010}-{revision}.parquet"),
        }
    }

    /// 17 and 0 for `0000000017.parquet`.
    fn parse(name: &str) -> Option<Self> {
        let stem = name.strip_suffix(".parquet")?;
        let (number, revision) = stem.split_once('-').unwrap_or((stem, "0"));
        let id = Self {
            number: number.parse().ok()?,
            revision: revision.parse().ok()?,
        };
        (id.name() == name).then_some(id)
    }
}

/// One file in `data`.
#[derive(Debug)]
struct DataFile {
    id: FileId,
    path: PathBuf,
    rows: u64,
    bytes: u64,
    /// No committed version needs it.
    unused: AtomicBool,
    /// Nobody else may open the database while this file may have to go.
    _lock: Arc<fs::File>,
}

impl Drop for DataFile {
    fn drop(&mut self) {
        if *self.unused.get_mut() {
            // One that stays behind is removed when the database opens.
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl DataFile {
    /// The written file, once it is safe on the disk.
    async fn finish(mut self, rows: u64) -> DfResult<Arc<Self>> {
        step();
        let path = self.path.clone();
        let bytes = blocking(move || {
            let file = fs::File::open(&path)?;
            file.sync_all()?;
            sync_directory(path.parent().unwrap())?;
            Ok(file.metadata()?.len())
        })
        .await?;
        step();
        (self.rows, self.bytes) = (rows, bytes);
        Ok(Arc::new(self))
    }
}

/// `work` on a thread that may wait for the disk.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> DfResult<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?
        .map_err(DataFusionError::IoError)
}

/// Make new names in `path` survive a power failure.
fn sync_directory(path: &Path) -> io::Result<()> {
    // Windows has no such thing, and its renames do not need it.
    if cfg!(unix) {
        fs::File::open(path)?.sync_all()?;
    }
    Ok(())
}

/// One version of one table.
struct Table {
    /// Another table of the same name has another id.
    id: u64,
    layout: Arc<Layout>,
    /// By number, which is the order of their rows.
    files: Vec<Arc<DataFile>>,
    /// None without files.
    parquet: Option<ParquetTable>,
}

impl Table {
    /// `before` is the version this one replaces, if there is one.
    fn new(
        id: u64,
        layout: Arc<Layout>,
        mut files: Vec<Arc<DataFile>>,
        columns: &ColumnCache,
        before: Option<&Table>,
    ) -> DfResult<Arc<Self>> {
        files.sort_by_key(|f| f.id.number);
        let parquet = (!files.is_empty())
            .then(|| {
                let urls = files
                    .iter()
                    .map(|f| url(&f.path))
                    .collect::<DfResult<_>>()?;
                let before = before.and_then(|t| t.parquet.as_ref());
                ParquetTable::of_files(urls, layout.stored_schema(), columns.clone(), before)
            })
            .transpose()?;
        Ok(Arc::new(Self {
            id,
            layout,
            files,
            parquet,
        }))
    }
}

/// `path` itself, not a pattern, whatever characters it has.
fn url(path: &Path) -> DfResult<ListingTableUrl> {
    let url = url::Url::from_file_path(path)
        .map_err(|()| exec_datafusion_err!("{} is not a file path", path.display()))?;
    ListingTableUrl::try_new(url, None)
}

/// One version of the database.
#[derive(Clone, Default)]
struct Version {
    tables: BTreeMap<String, Arc<Table>>,
    /// The statement that created each view.
    views: BTreeMap<String, String>,
}

impl Version {
    fn files(&self) -> impl Iterator<Item = &Arc<DataFile>> {
        self.tables.values().flat_map(|table| &table.files)
    }

    fn has(&self, name: &str) -> bool {
        self.tables.contains_key(name) || self.views.contains_key(name)
    }

    fn manifest(&self, next: u64) -> DfResult<String> {
        let mut tables = Map::new();
        for (name, table) in &self.tables {
            let file = |f: &Arc<DataFile>| json!({ "file": f.id.name(), "rows": f.rows, "bytes": f.bytes });
            let mut entry = Map::new();
            entry.insert("id".into(), table.id.into());
            table.layout.write(&mut entry)?;
            let files: Vec<_> = table.files.iter().map(file).collect();
            entry.insert("files".into(), files.into());
            tables.insert(name.clone(), entry.into());
        }
        let first = self.tables.values().all(|t| t.layout.is_plain())
            && self.files().all(|f| f.id.revision == 0);
        let manifest = json!({
            "format": if first { FORMAT_1 } else { FORMAT },
            "next": next,
            "tables": tables,
            "views": self.views,
        });
        Ok(format!("{manifest:#}\n"))
    }
}

/// An Arrow schema as an IPC stream without rows, whose format is stable.
fn encode(schema: &Schema) -> DfResult<String> {
    let mut writer = StreamWriter::try_new(Vec::new(), schema)?;
    writer.finish()?;
    Ok(BASE64_STANDARD.encode(writer.into_inner()?))
}

fn decode(text: &str) -> Option<SchemaRef> {
    let bytes = BASE64_STANDARD.decode(text).ok()?;
    Some(StreamReader::try_new(bytes.as_slice(), None).ok()?.schema())
}

/// What a statement did to the plan it got.
pub(super) enum Step {
    /// Run the plan for its rows.
    Run(LogicalPlan),
    /// Run the plan for its effect.
    Write(LogicalPlan),
    /// Nothing is left to do.
    Done,
}

type StateOf = Box<dyn Fn() -> Option<SessionState> + Send + Sync>;

pub(super) struct Store {
    root: PathBuf,
    read_only: bool,
    columns: ColumnCache,
    /// The next number of a file or table.
    next: AtomicU64,
    current: Mutex<Version>,
    /// Tables of this connection only: registered data and external tables.
    session: Mutex<BTreeMap<String, Arc<dyn TableProvider>>>,
    /// The settings of the connection, while it is open.
    state: OnceLock<StateOf>,
    /// Shared with the connection. Held by a statement that needs the files of a table to stay as they are
    /// until it commits: `UPDATE`, `DELETE`, `ALTER TABLE` and merges.
    changing: Arc<tokio::sync::Mutex<()>>,
    /// Held while a commit is prepared.
    turn: tokio::sync::Mutex<()>,
    /// Open while statements look up tables, closed while a commit lands.
    gate: RwLock<()>,
    /// A commit of unknown outcome happened.
    broken: AtomicBool,
    lock: Arc<fs::File>,
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store")
            .field("root", &self.root)
            .field("read_only", &self.read_only)
            .finish_non_exhaustive()
    }
}

impl Store {
    /// Open the database in `root`, or make one there.
    pub(super) fn open(
        root: &Path,
        read_only: bool,
        columns: ColumnCache,
        changing: Arc<tokio::sync::Mutex<()>>,
    ) -> Result<Arc<Self>> {
        let shown = root.display();
        let failed = |e: io::Error| {
            let e = io::Error::new(e.kind(), format!("cannot open the database {shown}: {e}"));
            Error::from(DataFusionError::IoError(e))
        };
        if root.exists() && !root.is_dir() {
            return Err(Error::user(format!(
                "cannot open the database {shown}: it is a file, and a database is a directory"
            )));
        }
        let exists = root.join(MANIFEST).exists();
        if !exists {
            if read_only {
                return Err(Error::user(format!("there is no database at {shown}")));
            }
            fs::create_dir_all(root).map_err(failed)?;
            // Left by a crash while it was made, or someone else's files.
            for entry in fs::read_dir(root).map_err(failed)? {
                let name = entry.map_err(failed)?.file_name();
                if ![DATA, LOCK, NEXT_MANIFEST].iter().any(|ours| name == *ours) {
                    return Err(Error::user(format!(
                        "cannot make a database at {shown}: the directory has other files"
                    )));
                }
            }
        }
        let root = root.canonicalize().map_err(failed)?;
        let lock = lock(&root, read_only).map_err(|e| match e.kind() {
            Io::WouldBlock => Error::user(format!(
                "the database {shown} is open elsewhere; only connections that are all \
                 read-only can share it"
            )),
            _ => failed(e),
        })?;
        let store = Self {
            read_only,
            columns,
            next: AtomicU64::new(1),
            current: Mutex::default(),
            session: Mutex::default(),
            state: OnceLock::new(),
            changing,
            turn: tokio::sync::Mutex::new(()),
            gate: RwLock::new(()),
            broken: AtomicBool::new(false),
            lock: Arc::new(lock),
            root,
        };
        if !read_only {
            fs::create_dir_all(store.root.join(DATA)).map_err(failed)?;
        }
        // Another process may have made it since.
        if store.root.join(MANIFEST).exists() {
            store.load()?;
            if !read_only {
                store.clean().map_err(failed)?;
            }
        } else {
            let manifest = Version::default().manifest(1)?;
            step();
            write_manifest(&store.root, &manifest).map_err(failed)?;
            fs::rename(store.root.join(NEXT_MANIFEST), store.root.join(MANIFEST))
                .and_then(|()| sync_directory(&store.root))
                .map_err(failed)?;
            step();
        }
        Ok(Arc::new(store))
    }

    fn load(&self) -> Result<()> {
        let path = self.root.join(MANIFEST);
        let damaged = |what: &str| {
            Error::user(format!(
                "the database {} is damaged: {what}",
                self.root.display()
            ))
        };
        let text = fs::read_to_string(&path).map_err(DataFusionError::IoError)?;
        let manifest: Value =
            serde_json::from_str(&text).map_err(|e| damaged(&format!("{MANIFEST}: {e}")))?;
        let unreadable = || damaged(&format!("{MANIFEST} has an unknown content"));
        match manifest["format"].as_u64() {
            Some(FORMAT_1..=FORMAT) => {}
            Some(format) if format > FORMAT => {
                return Err(Error::user(format!(
                    "the database {} was written by a newer version of Cuberel",
                    self.root.display()
                )));
            }
            _ => return Err(unreadable()),
        }
        let mut version = Version::default();
        for (name, table) in manifest["tables"].as_object().ok_or_else(unreadable)? {
            let mut files = Vec::new();
            for file in table["files"].as_array().ok_or_else(unreadable)? {
                let name = file["file"].as_str().ok_or_else(unreadable)?;
                let id = FileId::parse(name).ok_or_else(unreadable)?;
                let file = DataFile {
                    id,
                    path: self.path(id),
                    rows: file["rows"].as_u64().ok_or_else(unreadable)?,
                    bytes: file["bytes"].as_u64().ok_or_else(unreadable)?,
                    unused: AtomicBool::new(false),
                    _lock: self.lock.clone(),
                };
                match fs::metadata(&file.path) {
                    Ok(found) if found.len() == file.bytes => {}
                    Ok(_) => return Err(damaged(&format!("{DATA}/{name} has another size"))),
                    Err(e) => return Err(damaged(&format!("{DATA}/{name}: {e}"))),
                }
                files.push(Arc::new(file));
            }
            let id = table["id"].as_u64().ok_or_else(unreadable)?;
            let layout = Arc::new(Layout::read(table).ok_or_else(unreadable)?);
            let table = Table::new(id, layout, files, &self.columns, None)?;
            version.tables.insert(name.clone(), table);
        }
        for (name, sql) in manifest["views"].as_object().ok_or_else(unreadable)? {
            let sql = sql.as_str().ok_or_else(unreadable)?;
            version.views.insert(name.clone(), sql.to_owned());
        }
        let next = manifest["next"].as_u64().ok_or_else(unreadable)?;
        self.next.store(next, Ordering::Relaxed);
        *self.current.lock().unwrap() = version;
        Ok(())
    }

    /// Remove what a crash left behind.
    fn clean(&self) -> io::Result<()> {
        let version = self.current.lock().unwrap();
        let used: HashSet<FileId> = version.files().map(|f| f.id).collect();
        for entry in fs::read_dir(self.root.join(DATA))? {
            let entry = entry?;
            let name = entry.file_name();
            // A name with a suffix belongs to a file that was not complete.
            let ours = name.to_str().and_then(|name| {
                let (name, rest) = name.split_once('#').unwrap_or((name, ""));
                Some((FileId::parse(name)?, rest))
            });
            if ours.is_some_and(|(id, rest)| !rest.is_empty() || !used.contains(&id)) {
                fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }

    /// Serve `context`'s tables. Call it before anything else is done with
    /// the context.
    pub(super) fn install(self: &Arc<Self>, context: &SessionContext) -> DfResult<()> {
        let catalog = context.catalog(CATALOG);
        let catalog = catalog.ok_or_else(|| exec_datafusion_err!("no default catalog"))?;
        catalog.register_schema(SCHEMA, Arc::new(Tables(self.clone())))?;
        Ok(())
    }

    /// Plan views with the settings of `context`.
    pub(super) fn attach(&self, context: &SessionContext) {
        let state = context.state_weak_ref();
        let state: StateOf = Box::new(move || Some(state.upgrade()?.read().clone()));
        let _ = self.state.set(state);
    }

    fn path(&self, id: FileId) -> PathBuf {
        self.root.join(DATA).join(id.name())
    }

    /// The first of `count` numbers that nothing else has.
    fn numbers(&self, count: u64) -> u64 {
        self.next.fetch_add(count, Ordering::Relaxed)
    }

    /// A file to write. It goes away unless it is committed.
    fn file(&self, id: FileId) -> DataFile {
        DataFile {
            id,
            path: self.path(id),
            rows: 0,
            bytes: 0,
            unused: AtomicBool::new(true),
            _lock: self.lock.clone(),
        }
    }

    /// While this is held, every lookup of a table sees the same version.
    pub(super) async fn pinned(&self) -> RwLockReadGuard<'_, ()> {
        self.gate.read().await
    }

    fn writable(&self) -> DfResult<()> {
        if self.read_only {
            return plan_err!("the database is open read-only");
        }
        if self.broken.load(Ordering::Acquire) {
            return exec_err!(
                "an earlier write failed and may or may not have taken effect; \
                 open the database again to go on"
            );
        }
        Ok(())
    }

    /// Make the version that `change` makes of the current one the new one,
    /// and wait until it is safe. Nothing happens if `change` returns false.
    async fn commit(&self, change: impl FnOnce(&mut Version) -> DfResult<bool>) -> DfResult<()> {
        let _turn = self.turn.lock().await;
        self.writable()?;
        let before = self.current.lock().unwrap().clone();
        let mut after = before.clone();
        if !change(&mut after)? {
            return Ok(());
        }
        let manifest = after.manifest(self.next.load(Ordering::Relaxed))?;
        let (root, lock) = (self.root.clone(), self.lock.clone());
        // The thread keeps the lock, also when nobody waits for it any more.
        blocking(move || {
            let _lock = lock;
            write_manifest(&root, &manifest)
        })
        .await?;
        let _alone = self.gate.write().await;
        // Nothing below waits, so a statement that is stopped has either
        // committed or not begun to.
        fs::rename(self.root.join(NEXT_MANIFEST), self.root.join(MANIFEST))?;
        step();
        // The manifest names them now. Should the sync fail, either version
        // may be found after a crash, so the files of both stay.
        for file in after.files() {
            file.unused.store(false, Ordering::Relaxed);
        }
        if let Err(e) = sync_directory(&self.root) {
            self.broken.store(true, Ordering::Release);
            return Err(e.into());
        }
        step();
        let used: HashSet<FileId> = after.files().map(|f| f.id).collect();
        for file in before.files().filter(|f| !used.contains(&f.id)) {
            file.unused.store(true, Ordering::Relaxed);
        }
        *self.current.lock().unwrap() = after;
        drop(before);
        step();
        Ok(())
    }

    /// The table behind `provider`, if it is a stored one, whatever its version.
    pub(super) fn identity(provider: &Arc<dyn TableProvider>) -> Option<u64> {
        Some(provider.downcast_ref::<Stored>()?.table.id)
    }

    /// The stored table behind `provider`, for a statement that changes it.
    pub(super) fn target(
        self: &Arc<Self>,
        provider: &Arc<dyn TableProvider>,
    ) -> Option<Arc<dyn Editable>> {
        let stored = provider.downcast_ref::<Stored>()?;
        Some(Arc::new(Files {
            store: self.clone(),
            name: stored.name.clone(),
            table: stored.table.clone(),
        }))
    }

    /// Commit `copies` in place of files of a table; None removes the file.
    async fn replace(
        &self,
        name: &str,
        id: u64,
        copies: Vec<(FileId, Option<Arc<DataFile>>)>,
    ) -> DfResult<()> {
        self.commit(|version| {
            let Some(now) = version.tables.get_mut(name).filter(|t| t.id == id) else {
                return exec_err!("table '{name}' was dropped, replaced or altered meanwhile");
            };
            let mut files = now.files.clone();
            for (old, copy) in copies {
                let Some(at) = files.iter().position(|f| f.id == old) else {
                    return exec_err!("the rows of table '{name}' were overwritten meanwhile");
                };
                match copy {
                    Some(copy) => files[at] = copy,
                    None => drop(files.remove(at)),
                }
            }
            *now = Table::new(id, now.layout.clone(), files, &self.columns, Some(now))?;
            Ok(true)
        })
        .await
    }

    /// Merge the small files at the end of a table, so that many small
    /// inserts do not leave as many files. Rows keep their order.
    async fn merge(&self, name: &str, id: u64) -> DfResult<()> {
        // A later insert merges them.
        let Ok(_changing) = self.changing.try_lock() else {
            return Ok(());
        };
        loop {
            let table = self.current.lock().unwrap().tables.get(name).cloned();
            let Some(table) = table.filter(|t| t.id == id) else {
                return Ok(());
            };
            let count = small(&table.files);
            if count == 0 {
                return Ok(());
            }
            let small = table.files[table.files.len() - count..].to_vec();
            let merged = merge_files(
                self.file(FileId::new(self.numbers(1))),
                small.clone(),
                table.layout.clone(),
            )
            .await?;
            self.commit(|version| {
                let Some(now) = version.tables.get_mut(name).filter(|t| t.id == id) else {
                    return exec_err!("the table is gone");
                };
                // Others may have added files behind them, or merged them.
                let first = small[0].id;
                let at = now.files.iter().position(|f| f.id == first);
                let same = |at: usize| {
                    let found = now.files.get(at..at + small.len());
                    found.is_some_and(|f| f.iter().zip(&small).all(|(a, b)| a.id == b.id))
                };
                let Some(at) = at.filter(|&at| same(at)) else {
                    return exec_err!("the files are gone");
                };
                let mut files = now.files.clone();
                files.splice(at..at + small.len(), [merged]);
                *now = Table::new(id, now.layout.clone(), files, &self.columns, Some(now))?;
                Ok(true)
            })
            .await?;
        }
    }

    /// Which of this database's tables `name` is, if it is one.
    fn local<'a>(&self, state: &SessionState, name: &'a TableReference) -> Option<&'a str> {
        let catalog = &state.config_options().catalog;
        let schema = name.schema().unwrap_or(&catalog.default_schema);
        let database = name.catalog().unwrap_or(&catalog.default_catalog);
        (schema == SCHEMA && database == CATALOG).then(|| name.table())
    }

    /// Take over statements that change the database. The caller must not
    /// hold [`Self::pinned`]. `defaults` has the text of the DEFAULT of each
    /// column that a `CREATE TABLE` declares.
    pub(super) async fn statement(
        self: &Arc<Self>,
        state: &SessionState,
        plan: LogicalPlan,
        defaults: Vec<Option<String>>,
    ) -> DfResult<Step> {
        let LogicalPlan::Ddl(ddl) = plan else {
            return Ok(Step::Run(plan));
        };
        match ddl {
            DdlStatement::CreateMemoryTable(create) if !create.temporary => {
                self.create_table(state, create, defaults)
            }
            DdlStatement::CreateView(create) if !create.temporary => {
                self.create_view(state, create).await
            }
            DdlStatement::DropTable(drop) => {
                let dropped = match self.local(state, &drop.name) {
                    Some(name) => self.drop_table(name).await?,
                    None => false,
                };
                match dropped || drop.if_exists {
                    true => Ok(Step::Done),
                    false => exec_err!("Table '{}' doesn't exist.", drop.name),
                }
            }
            DdlStatement::DropView(drop) => {
                let name = self.local(state, &drop.name);
                let found = name.filter(|n| self.current.lock().unwrap().views.contains_key(*n));
                if let Some(name) = found {
                    self.commit(|version| {
                        version.views.remove(name);
                        Ok(true)
                    })
                    .await?;
                }
                match found.is_some() || drop.if_exists {
                    true => Ok(Step::Done),
                    false => exec_err!("View '{}' doesn't exist.", drop.name),
                }
            }
            DdlStatement::CreateCatalogSchema(_)
            | DdlStatement::CreateCatalog(_)
            | DdlStatement::DropCatalogSchema(_) => {
                not_impl_err!("a database on disk has one schema, {SCHEMA}")
            }
            ddl => Ok(Step::Run(LogicalPlan::Ddl(ddl))),
        }
    }

    fn create_table(
        self: &Arc<Self>,
        state: &SessionState,
        create: CreateMemoryTable,
        mut defaults: Vec<Option<String>>,
    ) -> DfResult<Step> {
        self.writable()?;
        let Some(name) = self.local(state, &create.name) else {
            return plan_err!("a database on disk has one schema, {SCHEMA}");
        };
        let exists = self.exists(name);
        if exists && create.if_not_exists {
            return Ok(Step::Done);
        }
        if exists && !create.or_replace {
            return exec_err!("Table '{name}' already exists");
        }
        // The columns as declared; NOT NULL that a query happens to imply is
        // not a promise about later rows.
        let declared =
            matches!(create.input.as_ref(), LogicalPlan::EmptyRelation(e) if !e.produce_one_row);
        let mut names = HashSet::new();
        let mut fields = Vec::new();
        for field in create.input.schema().fields() {
            if !names.insert(field.name()) {
                return plan_err!("the table would have two columns named '{}'", field.name());
            }
            let nullable = field.is_nullable() || !declared;
            let field = field.as_ref().clone().with_nullable(nullable);
            fields.push(field.with_metadata(HashMap::new()));
        }
        if !create.column_defaults.is_empty() && defaults.iter().all(Option::is_none) {
            return not_impl_err!("DEFAULT in a prepared CREATE TABLE of a database on disk");
        }
        for (name, default) in &create.column_defaults {
            let field = fields.iter().find(|f| f.name() == name);
            let field = field.ok_or_else(|| exec_datafusion_err!("no column '{name}'"))?;
            default
                .clone()
                .cast_to(field.data_type(), &DFSchema::empty())?;
        }
        defaults.resize(fields.len(), None);
        let layout = Arc::new(Layout::new(Arc::new(Schema::new(fields)), defaults));
        let target = Target::Create {
            replace: create.or_replace,
            keep: create.if_not_exists,
        };
        let table = Table::new(self.numbers(1), layout, Vec::new(), &self.columns, None)?;
        let provider = Stored {
            store: self.clone(),
            name: name.to_owned(),
            table,
            defaults: HashMap::new(),
            target,
        };
        Ok(Step::Write(LogicalPlan::Dml(DmlStatement::new(
            create.name.clone(),
            provider_as_source(Arc::new(provider)),
            WriteOp::Insert(InsertOp::Append),
            create.input,
        ))))
    }

    async fn create_view(&self, state: &SessionState, create: CreateView) -> DfResult<Step> {
        self.writable()?;
        let Some(name) = self.local(state, &create.name) else {
            return plan_err!("a database on disk has one schema, {SCHEMA}");
        };
        let Some(sql) = create.definition else {
            return plan_err!("a view needs its definition");
        };
        view(create.input.as_ref().clone(), None)?;
        // What it reads must be there when the database is opened again, and
        // must not be the view itself.
        let (mut pending, mut seen) = (vec![sql.clone()], HashSet::new());
        while let Some(sql) = pending.pop() {
            for used in sources(state, &sql)? {
                let Some(used) = self.local(state, &used) else {
                    continue;
                };
                if used == name {
                    return plan_err!("the view '{name}' would read itself");
                }
                if self.session.lock().unwrap().contains_key(used) {
                    return plan_err!(
                        "a view in a database on disk cannot read '{used}', which only this \
                         connection has; CREATE TABLE ... AS SELECT stores it"
                    );
                }
                let definition = self.current.lock().unwrap().views.get(used).cloned();
                if let Some(definition) = definition.filter(|_| seen.insert(used.to_owned())) {
                    pending.push(definition);
                }
            }
        }
        self.commit(|version| {
            if version.tables.contains_key(name) || self.session.lock().unwrap().contains_key(name)
            {
                return exec_err!("there is a table named '{name}'");
            }
            if version.views.contains_key(name) && !create.or_replace {
                return exec_err!("View '{name}' already exists");
            }
            version.views.insert(name.to_owned(), sql);
            Ok(true)
        })
        .await?;
        Ok(Step::Done)
    }

    async fn drop_table(&self, name: &str) -> DfResult<bool> {
        if self.session.lock().unwrap().remove(name).is_some() {
            return Ok(true);
        }
        if !self.current.lock().unwrap().tables.contains_key(name) {
            return Ok(false);
        }
        let mut dropped = false;
        self.commit(|version| {
            dropped = version.tables.remove(name).is_some();
            Ok(dropped)
        })
        .await?;
        Ok(dropped)
    }

    fn exists(&self, name: &str) -> bool {
        self.current.lock().unwrap().has(name) || self.session.lock().unwrap().contains_key(name)
    }

    /// A table of this connection, in place of one of that name.
    pub(super) fn register(&self, name: &str, table: Arc<dyn TableProvider>) -> DfResult<()> {
        if self.current.lock().unwrap().has(name) {
            return exec_err!(
                "the database has a table or view named '{name}'; register the data under \
                 another name"
            );
        }
        self.session.lock().unwrap().insert(name.to_owned(), table);
        Ok(())
    }

    /// `plan` with the current version of every table it reads: a prepared
    /// statement may be older.
    pub(super) fn refreshed(&self, plan: LogicalPlan) -> DfResult<LogicalPlan> {
        use ::datafusion::common::tree_node::Transformed;
        let find = |name: &str, id: u64| {
            let now = self.current.lock().unwrap().tables.get(name).cloned();
            match now.filter(|now| now.id == id) {
                Some(table) => Ok(table),
                None => plan_err!(
                    "table '{name}' was dropped, replaced or altered since the statement was \
                     prepared"
                ),
            }
        };
        let plan = plan.transform_up_with_subqueries(|node| {
            let LogicalPlan::TableScan(mut scan) = node else {
                return change::current(node, find);
            };
            // The plan of a prepared statement went through the optimizer.
            let provider = unmarked(source_as_provider(&scan.source)?);
            let Some(stored) = provider.downcast_ref::<Stored>() else {
                return change::current(LogicalPlan::TableScan(scan), find);
            };
            let table = find(&stored.name, stored.table.id)?;
            scan.source = provider_as_source(Arc::new(Stored {
                store: stored.store.clone(),
                name: stored.name.clone(),
                table,
                defaults: HashMap::new(),
                target: Target::Existing,
            }));
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        })?;
        Ok(plan.data)
    }
}

/// The tables and views that the view which `sql` creates reads.
fn sources(state: &SessionState, sql: &str) -> DfResult<Vec<TableReference>> {
    let dialect = state.config_options().sql_parser.dialect;
    let statement = match state.sql_to_statement(sql, &dialect)? {
        Statement::Statement(statement) => *statement,
        _ => return plan_err!("unknown definition of a view"),
    };
    // Without the name that it defines.
    let sqlparser::ast::Statement::CreateView(view) = statement else {
        return plan_err!("unknown definition of a view");
    };
    let query = sqlparser::ast::Statement::Query(view.query);
    state.resolve_table_references(&Statement::Statement(Box::new(query)))
}

/// A view of `plan`, with the types that its rows will have.
fn view(plan: LogicalPlan, definition: Option<String>) -> DfResult<ViewTable> {
    let plan = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())]).execute_and_check(
        plan,
        &ConfigOptions::default(),
        |_, _| {},
    )?;
    let mut names = HashSet::new();
    for field in plan.schema().fields() {
        if !names.insert(field.name().clone()) {
            return plan_err!("the view would have two columns named '{}'", field.name());
        }
    }
    Ok(ViewTable::new(plan, definition))
}

fn lock(root: &Path, read_only: bool) -> io::Result<fs::File> {
    let path = root.join(LOCK);
    let file = match read_only {
        true => fs::File::open(&path)?,
        false => (fs::OpenOptions::new().read(true).write(true))
            .create(true)
            .truncate(false)
            .open(&path)?,
    };
    let locked = match read_only {
        true => file.try_lock_shared(),
        false => file.try_lock(),
    };
    match locked {
        Ok(()) => Ok(file),
        Err(fs::TryLockError::WouldBlock) => Err(Io::WouldBlock.into()),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

fn write_manifest(root: &Path, text: &str) -> io::Result<()> {
    let mut file = fs::File::create(root.join(NEXT_MANIFEST))?;
    let (half, rest) = text.as_bytes().split_at(text.len() / 2);
    file.write_all(half)?;
    step();
    file.write_all(rest)?;
    step();
    file.sync_all()?;
    step();
    Ok(())
}

/// How many files at the end of a table should become one. Sizes grow by
/// steps of [`MERGE_FILES`], so a row is written again only a few times.
fn small(files: &[Arc<DataFile>]) -> usize {
    let mut limit = MERGE_FILES as u64;
    while limit <= MERGE_ROWS {
        let tail: Vec<_> = files.iter().rev().take_while(|f| f.rows < limit).collect();
        let rows: u64 = tail.iter().map(|f| f.rows).sum();
        let bytes: u64 = tail.iter().map(|f| f.bytes).sum();
        if rows > MERGE_ROWS || bytes > MERGE_BYTES {
            return 0;
        }
        if tail.len() >= MERGE_FILES {
            return tail.len();
        }
        limit *= MERGE_FILES as u64;
    }
    0
}

/// Write the rows of `files` to `into`.
async fn merge_files(
    into: DataFile,
    files: Vec<Arc<DataFile>>,
    layout: Arc<Layout>,
) -> DfResult<Arc<DataFile>> {
    let rows = files.iter().map(|f| f.rows).sum();
    let work = move || -> DfResult<DataFile> {
        let properties = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
            .set_max_row_group_row_count(Some(GROUP_ROWS))
            .build();
        let file = fs::File::create(&into.path)?;
        let mut writer = ArrowWriter::try_new(file, layout.stored_schema(), Some(properties))?;
        let columns: Vec<usize> = (0..layout.stored.len()).collect();
        for file in files {
            for batch in read::batches(&file, &layout, &columns, None)? {
                writer.write(&batch?)?;
            }
        }
        writer.close()?;
        Ok(into)
    };
    // The thread keeps the files, also when nobody waits for it any more.
    let merged = tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))??;
    merged.finish(rows).await
}

/// What becomes of rows that are written.
#[derive(Clone, Copy, Debug)]
enum Target {
    /// They go to the table, or replace its rows.
    Existing,
    /// They are the first of a new table.
    Create {
        replace: bool,
        /// Leave a table that exists by then as it is.
        keep: bool,
    },
}

/// Whether `table` is one of a database on disk whose scans are those of its
/// files: renamed columns have other names there.
pub(crate) fn reads_parquet(table: &dyn TableProvider) -> bool {
    let stored = table.downcast_ref::<Stored>();
    stored.is_some_and(|stored| !stored.table.layout.renamed())
}

/// A table at one version.
struct Stored {
    store: Arc<Store>,
    name: String,
    table: Arc<Table>,
    defaults: HashMap<String, Expr>,
    target: Target,
}

impl fmt::Debug for Stored {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stored")
            .field("name", &self.name)
            .field("files", &self.table.files.len())
            .finish_non_exhaustive()
    }
}

impl Stored {
    /// `filter` with the names that the files have.
    fn stored(&self, filter: &Expr) -> DfResult<Expr> {
        use ::datafusion::common::tree_node::{Transformed, TreeNode};
        let layout = &self.table.layout;
        if !layout.renamed() {
            return Ok(filter.clone());
        }
        let filter = filter.clone().transform(|expr| {
            let Expr::Column(column) = &expr else {
                return Ok(Transformed::no(expr));
            };
            let stored = &layout.stored[layout.schema.index_of(&column.name)?];
            let column = Column::new(column.relation.clone(), stored);
            Ok(Transformed::yes(Expr::Column(column)))
        })?;
        Ok(filter.data)
    }

    /// `plan`, a scan of the files, which must stay until it is gone.
    fn holding(&self, plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let scan = plan.downcast_ref::<DataSourceExec>();
        let files = scan.and_then(|s| s.data_source().downcast_ref::<FileScanConfig>());
        let Some(mut scan) = files.cloned() else {
            // The columns are in memory, there is nothing to read, or only the
            // rows that the query shows.
            return holding(plan, self.table.clone());
        };
        for group in &mut scan.file_groups {
            let held = std::mem::take(group)
                .into_inner()
                .into_iter()
                .map(|file| file.with_extension(Held(self.table.clone())));
            *group = FileGroup::new(held.collect());
        }
        DataSourceExec::from_data_source(scan)
    }
}

#[async_trait::async_trait]
impl TableProvider for Stored {
    fn schema(&self) -> SchemaRef {
        self.table.layout.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.defaults.get(column)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let Some(parquet) = &self.table.parquet else {
            let schema = match projection {
                Some(p) => Arc::new(self.schema().project(p)?),
                None => self.schema(),
            };
            return Ok(Arc::new(EmptyExec::new(schema)));
        };
        let layout = &self.table.layout;
        if layout.renamed() {
            let filters: Vec<Expr> = filters
                .iter()
                .map(|filter| self.stored(filter))
                .collect::<DfResult<_>>()?;
            let plan = parquet.scan(state, projection, &filters, limit).await?;
            let plan = self.holding(plan);
            let every: Vec<usize> = (0..layout.stored.len()).collect();
            let columns = projection.unwrap_or(&every).iter().enumerate();
            let columns = columns.map(|(at, &column)| {
                let name = layout.schema.field(column).name().clone();
                (Arc::new(Place::new(&layout.stored[column], at)) as _, name)
            });
            let columns: Vec<(Arc<dyn PhysicalExpr>, String)> = columns.collect();
            return Ok(Arc::new(ProjectionExec::try_new(columns, plan)?));
        }
        let plan = parquet.scan(state, projection, filters, limit).await?;
        Ok(self.holding(plan))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        match &self.table.parquet {
            Some(parquet) => {
                let filters: Vec<Expr> = filters
                    .iter()
                    .map(|filter| self.stored(filter))
                    .collect::<DfResult<_>>()?;
                parquet.supports_filters_pushdown(&filters.iter().collect::<Vec<_>>())
            }
            None => Ok(vec![
                TableProviderFilterPushDown::Unsupported;
                filters.len()
            ]),
        }
    }

    async fn insert_into(
        &self,
        _: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        op: InsertOp,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        self.store.writable()?;
        (self.schema()).logically_equivalent_names_and_types(&input.schema())?;
        let overwrite = match op {
            InsertOp::Append => false,
            InsertOp::Overwrite => true,
            InsertOp::Replace => return not_impl_err!("REPLACE INTO"),
        };
        let insertion = Insertion {
            store: self.store.clone(),
            name: self.name.clone(),
            layout: match overwrite {
                true => Arc::new(self.table.layout.fresh()),
                false => self.table.layout.clone(),
            },
            id: self.table.id,
            target: self.target,
            overwrite,
        };
        Ok(Arc::new(WriteExec::new(input, insertion)))
    }
}

struct Held(#[allow(dead_code)] Arc<Table>);

/// The tables of the connection, as DataFusion looks them up.
struct Tables(Arc<Store>);

impl fmt::Debug for Tables {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[async_trait::async_trait]
impl SchemaProvider for Tables {
    fn table_names(&self) -> Vec<String> {
        let version = self.0.current.lock().unwrap();
        let session = self.0.session.lock().unwrap();
        (version.tables.keys())
            .chain(version.views.keys())
            .chain(session.keys())
            .cloned()
            .collect()
    }

    async fn table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        let store = &self.0;
        let version = store.current.lock().unwrap().clone();
        let state = || {
            let state = store.state.get().and_then(|state| state());
            state.ok_or_else(|| exec_datafusion_err!("the connection is closed"))
        };
        if let Some(table) = version.tables.get(name) {
            let mut defaults = HashMap::new();
            let fields = table.layout.schema.fields().iter();
            for (field, default) in fields.zip(&table.layout.defaults) {
                if let Some(default) = default {
                    let default = state()?.create_logical_expr(default, &DFSchema::empty())?;
                    defaults.insert(field.name().clone(), default);
                }
            }
            return Ok(Some(Arc::new(Stored {
                defaults,
                store: store.clone(),
                name: name.to_owned(),
                table: table.clone(),
                target: Target::Existing,
            })));
        }
        let Some(sql) = version.views.get(name) else {
            return Ok(store.session.lock().unwrap().get(name).cloned());
        };
        let state = state()?;
        let dialect = state.config_options().sql_parser.dialect;
        let create = state.sql_to_statement(sql, &dialect)?;
        let plan = Box::pin(plan(&state, create))
            .await
            .map_err(|e| e.context(format!("the view '{name}' cannot be used")))?;
        let LogicalPlan::Ddl(DdlStatement::CreateView(create)) = plan else {
            return exec_err!("the view '{name}' has an unknown definition");
        };
        let input = Arc::unwrap_or_clone(create.input);
        Ok(Some(Arc::new(view(input, Some(sql.clone()))?)))
    }

    async fn table_type(&self, name: &str) -> DfResult<Option<TableType>> {
        let version = self.0.current.lock().unwrap();
        if version.tables.contains_key(name) {
            return Ok(Some(TableType::Base));
        }
        if version.views.contains_key(name) {
            return Ok(Some(TableType::View));
        }
        let session = self.0.session.lock().unwrap();
        Ok(session.get(name).map(|table| table.table_type()))
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> DfResult<Option<Arc<dyn TableProvider>>> {
        use ::datafusion::datasource::MemTable;
        // Made by CREATE TABLE or CREATE VIEW without this module: its owner
        // would expect to find it again.
        if table.is::<MemTable>() || table.is::<ViewTable>() {
            return exec_err!(
                "'{name}' would not be stored; use Connection::sql to create it, or \
                 Connection::register for data of this connection only"
            );
        }
        self.0.register(&name, table)?;
        Ok(None)
    }

    fn deregister_table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        if self.0.current.lock().unwrap().has(name) {
            return exec_err!("use Connection::sql to drop '{name}'");
        }
        Ok(self.0.session.lock().unwrap().remove(name))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.0.exists(name)
    }
}
