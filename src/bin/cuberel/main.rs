//! The `cuberel` command: SQL from arguments, files, a pipe or a prompt.
mod output;
mod progress;
mod shell;

use cuberel::{
    Config,
    db::{DeviceChoice, parse_size},
};
use output::Format;
use shell::{Failure, Shell};
use std::{
    io::{IsTerminal, Read},
    process::ExitCode,
    time::Duration,
};

#[global_allocator]
static ALLOCATOR: cuberel::Allocator = cuberel::Allocator;

const USAGE: &str = "\
Run SQL over files and tables.

Usage: cuberel [OPTIONS] [SQL]

Without SQL or --file, statements come from standard input: a prompt on a
terminal, otherwise the piped text. A file path in quotes is a table:
  cuberel \"SELECT count(*) FROM 'data/*.parquet'\"

Options:
  -d, --database DIRECTORY Keep tables and views there; made if missing
                           (default in memory)
      --read-only          Do not change the database
  -c, --command SQL        Run SQL and exit; may be repeated
  -f, --file FILE          Run the statements of FILE and exit; may be repeated
  -o, --output FORMAT      table (default), csv, json or jsonl
      --max-rows N         Rows shown in a table; 0 for all (default 100 at a
                           prompt, otherwise all)
      --timing             Print how long each statement took
      --memory-limit SIZE  For queries and caches together, such as 4GB
                           (default 60% of the memory)
      --threads N          (default one per processor)
      --device DEVICE      auto (default), cpu or metal
      --timeout SECONDS    Stop each query that takes longer
  -h, --help
  -V, --version

Exit status: 0, 1 if a statement failed, 2 for wrong arguments, 130 after
Ctrl-C.";

enum Input {
    Text(String),
    File(String),
}

struct Arguments {
    database: Option<String>,
    config: Config,
    inputs: Vec<Input>,
    format: Format,
    max_rows: Option<usize>,
    timing: bool,
}

/// None for `--help` and `--version`, which are printed.
fn arguments(arguments: impl Iterator<Item = String>) -> Result<Option<Arguments>, String> {
    let mut found = Arguments {
        database: None,
        config: Config::new(),
        inputs: vec![],
        format: Format::Table,
        max_rows: None,
        timing: false,
    };
    let mut arguments = arguments;
    while let Some(argument) = arguments.next() {
        // `--name value` or `--name=value`.
        let (name, mut inline) = match argument.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (argument.as_str(), None),
        };
        let mut value = || {
            (inline.take())
                .or_else(|| arguments.next())
                .ok_or(format!("{name} needs a value"))
        };
        let wrong = |value: &str| format!("{name} cannot be {value:?}");
        match name {
            "-d" | "--database" => found.database = Some(value()?),
            "--read-only" => found.config = found.config.read_only(true),
            "-c" | "--command" => found.inputs.push(Input::Text(value()?)),
            "-f" | "--file" => found.inputs.push(Input::File(value()?)),
            "-o" | "--output" => {
                let value = value()?;
                found.format = Format::named(&value).ok_or(wrong(&value))?;
            }
            "--max-rows" => {
                let value = value()?;
                found.max_rows = Some(value.parse().map_err(|_| wrong(&value))?);
            }
            "--timing" => found.timing = true,
            "--memory-limit" => {
                let value = value()?;
                let bytes = parse_size(&value).ok_or(wrong(&value))?;
                found.config = found.config.memory_limit(bytes);
            }
            "--threads" => {
                let value = value()?;
                let threads = value.parse().map_err(|_| wrong(&value))?;
                found.config = found.config.threads(threads);
            }
            "--device" => {
                let value = value()?;
                found.config = found.config.device(match value.as_str() {
                    "auto" => DeviceChoice::Auto,
                    "cpu" => DeviceChoice::Cpu,
                    "metal" => DeviceChoice::Metal,
                    _ => return Err(wrong(&value)),
                });
            }
            "--timeout" => {
                let value = value()?;
                let seconds = value.parse().map_err(|_| wrong(&value))?;
                let timeout = Duration::try_from_secs_f64(seconds).map_err(|_| wrong(&value))?;
                found.config = found.config.timeout(timeout);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("cuberel {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            name if name.starts_with('-') => return Err(format!("unknown option {name}")),
            _ => found.inputs.push(Input::Text(argument.clone())),
        }
        if inline.is_some() {
            return Err(format!("{argument}: this option takes no value"));
        }
    }
    Ok(Some(found))
}

fn run(arguments: Arguments) -> Result<(), Failure> {
    let prompt = arguments.inputs.is_empty() && std::io::stdin().is_terminal();
    let max_rows = match (arguments.max_rows, prompt) {
        (Some(0), _) | (None, false) => usize::MAX,
        (Some(rows), _) => rows,
        (None, true) => 100,
    };
    let database = match arguments.database {
        Some(path) => arguments.config.open(path)?,
        None => arguments.config.connect()?,
    };
    let mut shell = Shell::new(database, arguments.format, max_rows, arguments.timing);
    shell.stop_on_signal(prompt);
    if prompt {
        return shell.prompt();
    }
    for input in &arguments.inputs {
        match input {
            Input::Text(text) => shell.script(text)?,
            Input::File(path) => shell.file(path)?,
        }
    }
    if arguments.inputs.is_empty() {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text)?;
        shell.script(&text)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments = match arguments(std::env::args().skip(1)) {
        Ok(Some(arguments)) => arguments,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("cuberel: {message}\nTry 'cuberel --help'.");
            return ExitCode::from(2);
        }
    };
    match run(arguments) {
        Ok(()) => ExitCode::SUCCESS,
        // Whoever read the output has seen enough, as `head` has.
        Err(Failure::Output(e)) if e.kind() == std::io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(failure) => {
            failure.print();
            ExitCode::from(failure.status())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Option<Arguments>, String> {
        arguments(line.split(' ').map(String::from))
    }

    #[test]
    fn options() {
        let found = parse("-d my.db -o csv --max-rows=5 --timing -c SELECT -f a.sql x").unwrap();
        let found = found.unwrap();
        assert_eq!(found.database.as_deref(), Some("my.db"));
        assert_eq!(found.format, Format::Csv);
        assert_eq!(found.max_rows, Some(5));
        assert!(found.timing);
        assert_eq!(found.inputs.len(), 3);
        for wrong in [
            "--nope",
            "-c",
            "-o xml",
            "--timing=yes",
            "--threads x",
            "--device tpu",
            "--timeout -1",
        ] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }
}
