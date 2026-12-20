//! Statements and dot commands, one after another.
use crate::{
    output::{Ended, Format, write},
    progress::Bar,
};
use cuberel::{
    Connection,
    db::{Error, ErrorKind, split_statements},
};
use rustyline::{DefaultEditor, error::ReadlineError};
use std::{
    io::{self, BufWriter, IsTerminal, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const HELP: &str = "\
Statements end with a semicolon. Lines that start with a dot are commands:
.device             The device queries use, and why
.help
.max-rows N         Rows shown in a table; 0 for all
.memory             Memory held by queries and caches
.output FORMAT      table, csv, json or jsonl
.profile FILE       Write a profile of the next query to FILE
.quit               Also Ctrl-D
.read FILE          Run the statements of FILE
.tables             The tables
.timing on|off      Print how long each statement took
EXPLAIN before a query shows its plan and where each operator runs.
Ctrl-C stops a query.";

/// Why the command ends.
pub enum Failure {
    Statement(Error),
    Command(String),
    Output(io::Error),
}

impl Failure {
    pub fn status(&self) -> u8 {
        match self {
            Self::Statement(e) if e.kind() == ErrorKind::Interrupted => 130,
            _ => 1,
        }
    }

    pub fn print(&self) {
        match self {
            Self::Command(message) => eprintln!("Error: {message}"),
            Self::Output(e) => eprintln!("Error: {e}"),
            Self::Statement(e) => {
                eprintln!("Error: {e}");
                if let Some(report) = e.report() {
                    eprintln!(
                        "\nPlease report it with the text below, after removing any private data:\n\n{report}"
                    );
                }
            }
        }
    }
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Statement(error)
    }
}
impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        Self::Output(error)
    }
}
impl From<Ended> for Failure {
    fn from(ended: Ended) -> Self {
        match ended {
            Ended::Query(e) => Self::Statement(e),
            Ended::Output(e) => Self::Output(e),
        }
    }
}

pub struct Shell {
    database: Connection,
    format: Format,
    max_rows: usize,
    timing: bool,
    /// Where the next query's profile goes.
    profile: Option<PathBuf>,
    /// A statement runs now.
    busy: Arc<AtomicBool>,
}

impl Shell {
    pub fn new(database: Connection, format: Format, max_rows: usize, timing: bool) -> Self {
        Self {
            database,
            format,
            max_rows,
            timing,
            profile: None,
            busy: Arc::default(),
        }
    }

    /// Ctrl-C stops the statement, and the command unless it has a `prompt`.
    pub fn stop_on_signal(&self, prompt: bool) {
        let (database, busy) = (self.database.clone(), self.busy.clone());
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            let Ok(runtime) = runtime else { return };
            let mut pressed = 0;
            while runtime.block_on(tokio::signal::ctrl_c()).is_ok() {
                pressed += 1;
                // Someone who presses again does not want to wait.
                if !prompt && (pressed > 1 || !busy.load(Ordering::Acquire)) {
                    std::process::exit(130);
                }
                database.interrupt();
            }
        });
    }

    /// Run a script; the first failure ends it.
    pub fn script(&mut self, text: &str) -> Result<(), Failure> {
        let mut rest = text;
        loop {
            // Commands stand on lines of their own between statements.
            let line = rest.trim_start();
            if line.starts_with('.') {
                let (command, after) = line.split_once('\n').unwrap_or((line, ""));
                if !self.command(command)? {
                    return Ok(());
                }
                rest = after;
                continue;
            }
            let end = next_command(rest);
            let (mut statements, last) = split_statements(&rest[..end]);
            statements.extend(Some(last).filter(|last| !last.is_empty()));
            for statement in statements {
                self.statement(&statement)?;
            }
            if end == rest.len() {
                return Ok(());
            }
            rest = &rest[end..];
        }
    }

    pub fn file(&mut self, path: &str) -> Result<(), Failure> {
        let text =
            std::fs::read_to_string(path).map_err(|e| Failure::Command(format!("{path}: {e}")))?;
        self.script(&text)
    }

    pub fn prompt(mut self) -> Result<(), Failure> {
        let device = self.database.device();
        println!(
            "cuberel {}, device {}. Type .help for help.",
            env!("CARGO_PKG_VERSION"),
            device.name
        );
        let failed = |e: ReadlineError| Failure::Output(io::Error::other(e));
        let mut editor = DefaultEditor::new().map_err(failed)?;
        let history = std::env::home_dir().map(|home| home.join(".cuberel_history"));
        if let Some(history) = &history {
            // There is none the first time.
            let _ = editor.load_history(history);
        }
        let mut text = String::new();
        loop {
            let prompt = match text.is_empty() {
                true => "cuberel> ",
                false => "    ...> ",
            };
            match editor.readline(prompt) {
                Ok(line) => text += &line,
                // Forget what was typed.
                Err(ReadlineError::Interrupted) => {
                    text.clear();
                    continue;
                }
                Err(ReadlineError::Eof) => break,
                Err(e) => return Err(failed(e)),
            }
            if text.trim().is_empty() {
                text.clear();
                continue;
            }
            let result = if text.starts_with('.') {
                let _ = editor.add_history_entry(text.trim());
                let result = self.command(&text);
                text.clear();
                result
            } else {
                let (statements, rest) = split_statements(&text);
                if rest.is_empty() {
                    let _ = editor.add_history_entry(text.trim());
                }
                text = match rest.is_empty() {
                    true => rest,
                    false => rest + "\n",
                };
                let mut results = statements.iter().map(|s| self.statement(s));
                results
                    .find(Result::is_err)
                    .unwrap_or(Ok(()))
                    .map(|()| true)
            };
            match result {
                Ok(true) => {}
                Ok(false) => break,
                Err(failure) => failure.print(),
            }
            if let Some(history) = &history {
                let _ = editor.append_history(history);
            }
        }
        Ok(())
    }

    fn statement(&mut self, sql: &str) -> Result<(), Failure> {
        self.busy.store(true, Ordering::Release);
        let result = self.run(sql);
        self.busy.store(false, Ordering::Release);
        result
    }

    fn run(&mut self, sql: &str) -> Result<(), Failure> {
        if let Some(path) = self.profile.take() {
            return self.write_profile(sql, &path);
        }
        let start = Instant::now();
        let show = io::stderr().is_terminal() && io::stdout().is_terminal();
        let bar = show.then(Bar::start);
        let rows = self.database.sql(sql)?;
        if let Some(bar) = &bar {
            bar.follow(rows.progress());
        }
        let mut out = Screen {
            bar,
            out: BufWriter::new(io::stdout().lock()),
        };
        let count = write(rows, self.format, self.max_rows, &mut out)?;
        out.flush()?;
        let took = start.elapsed();
        if self.format == Format::Table
            && let Some(query) = explained(sql)
        {
            self.placement(query, &mut out)?;
        }
        drop(out);
        if self.timing {
            let unit = if count == 1 { "row" } else { "rows" };
            eprintln!("{count} {unit}, {}", seconds(took));
        }
        Ok(())
    }

    /// Where the operators of an explained query run.
    fn placement(&self, query: &str, out: &mut dyn Write) -> Result<(), Failure> {
        let device = self.database.device();
        writeln!(out, "device: {} ({})", device.name, device.reason)?;
        if device.name == "cpu" {
            return Ok(());
        }
        // Not every statement has a placement.
        let Ok(profile) = self.database.explain(query) else {
            return Ok(());
        };
        let nodes = profile.json()["nodes"].as_array();
        for node in nodes.into_iter().flatten() {
            let text = |key: &str| node[key].as_str().unwrap_or_default().to_owned();
            let name = text("name");
            let placed = text("placement") == "device";
            if placed || name.contains("Aggregate") || name.contains("Join") {
                let place = if placed { device.name } else { "cpu" };
                writeln!(out, "  {place}: {name} ({})", text("reason"))?;
            }
        }
        Ok(out.flush()?)
    }

    fn write_profile(&self, sql: &str, path: &Path) -> Result<(), Failure> {
        let (_, profile) = self.database.profile(sql)?;
        (profile.write_new(path))
            .map_err(|e| Failure::Command(format!("{}: {e}", path.display())))?;
        println!("{profile}\nwritten to {}", path.display());
        Ok(())
    }

    /// Run a dot command. False ends the session.
    fn command(&mut self, line: &str) -> Result<bool, Failure> {
        let line = line.trim().trim_end_matches(';');
        let (name, argument) = match line.split_once(char::is_whitespace) {
            Some((name, argument)) => (name, argument.trim()),
            None => (line, ""),
        };
        let wrong = |expected: &str| Failure::Command(format!("{name} needs {expected}"));
        match name {
            ".help" => println!("{HELP}"),
            ".quit" | ".exit" => return Ok(false),
            ".device" => {
                let device = self.database.device();
                println!("{}: {}", device.name, device.reason);
            }
            ".memory" => {
                let memory = self.database.memory();
                let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
                println!(
                    "queries {:.1} MiB, caches {:.1} MiB, limit {:.0} MiB",
                    mib(memory.query_bytes + memory.adapter_bytes),
                    mib(memory.cached_bytes),
                    mib(memory.limit_bytes)
                );
            }
            ".tables" => self.statement(
                "SELECT table_schema, table_name, table_type FROM information_schema.tables \
                 WHERE table_schema <> 'information_schema' ORDER BY 1, 2",
            )?,
            ".output" => {
                self.format = Format::named(argument).ok_or_else(|| wrong(Format::NAMES))?
            }
            ".max-rows" => {
                self.max_rows = match argument.parse() {
                    Ok(0) => usize::MAX,
                    Ok(rows) => rows,
                    Err(_) => return Err(wrong("a number")),
                }
            }
            ".timing" => {
                self.timing = match argument {
                    "on" => true,
                    "off" => false,
                    _ => return Err(wrong("on or off")),
                }
            }
            ".profile" if argument.is_empty() => return Err(wrong("a file")),
            ".profile" => self.profile = Some(argument.into()),
            ".read" if argument.is_empty() => return Err(wrong("a file")),
            ".read" => self.file(argument)?,
            _ => {
                return Err(Failure::Command(format!(
                    "unknown command {name}; .help lists them"
                )));
            }
        }
        Ok(true)
    }
}

/// Standard output, where the progress bar makes way for the first rows.
struct Screen {
    bar: Option<Bar>,
    out: BufWriter<io::StdoutLock<'static>>,
}

impl Write for Screen {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        drop(self.bar.take());
        self.out.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        drop(self.bar.take());
        self.out.flush()
    }
}

/// Where the next command line starts, if it follows complete statements.
fn next_command(text: &str) -> usize {
    let mut at = 0;
    while let Some(next) = text[at..].find("\n.") {
        at += next + 1;
        // Not inside a string, a comment or a statement.
        if split_statements(&text[..at]).1.is_empty() {
            return at;
        }
    }
    text.len()
}

/// The query of `EXPLAIN query`, without options.
fn explained(sql: &str) -> Option<&str> {
    let (word, query) = sql.split_once(char::is_whitespace)?;
    let first = query.split_whitespace().next()?.to_ascii_lowercase();
    (word.eq_ignore_ascii_case("explain") && matches!(first.as_str(), "select" | "with"))
        .then_some(query)
}

fn seconds(time: Duration) -> String {
    let seconds = time.as_secs_f64();
    match seconds < 1.0 {
        true => format!("{:.1} ms", seconds * 1e3),
        false => format!("{seconds:.2} s"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_between_statements() {
        let text = "SELECT 1;\n.timing on\nSELECT '\n.x';";
        let at = next_command(text);
        assert_eq!(&text[at..], ".timing on\nSELECT '\n.x';");
        let rest = "SELECT '\n.x';";
        assert_eq!(next_command(rest), rest.len());
    }

    #[test]
    fn explained_queries() {
        assert_eq!(explained("EXPLAIN SELECT 1"), Some("SELECT 1"));
        assert_eq!(explained("explain\nwith a"), Some("with a"));
        assert_eq!(explained("EXPLAIN ANALYZE SELECT 1"), None);
        assert_eq!(explained("SELECT 1"), None);
    }
}
