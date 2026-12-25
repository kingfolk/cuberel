//! The `cuberel` command as a user runs it: arguments, pipes, files, errors
//! and a prompt on a terminal.
#![cfg(feature = "cli")]
use std::{
    io::{Read, Write},
    path::PathBuf,
    process::{Command, Output, Stdio},
};

/// A directory of its own, removed at the end.
struct Directory(PathBuf);
impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cuberel-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(arguments: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cuberel"))
        .args(["--device", "cpu", "--threads", "2"])
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // It may end without reading.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait_with_output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// Standard output of a run that succeeds.
fn says(arguments: &[&str], input: &str) -> String {
    let output = run(arguments, input);
    let errors = text(&output.stderr);
    assert!(output.status.success(), "{arguments:?}: {errors}");
    assert_eq!(errors, "", "{arguments:?}");
    text(&output.stdout)
}

const ROWS: &str =
    "SELECT * FROM (VALUES (1, 'a,b', [1, 2]), (2, NULL, NULL)) t(n, s, l) ORDER BY n";

#[test]
fn a_database_on_disk() {
    let place = std::env::temp_dir().join(format!("cuberel-cli-{}-db", std::process::id()));
    let _ = std::fs::remove_dir_all(&place);
    let database = place.to_str().unwrap();
    let made = run(&["-d", database, "CREATE TABLE t AS SELECT 41 AS a"], "");
    assert!(made.status.success(), "{made:?}");
    let output = run(
        &[
            "--database",
            database,
            "--read-only",
            "-o",
            "csv",
            "SELECT a + 1 AS b FROM t",
        ],
        "",
    );
    assert_eq!(text(&output.stdout), "b\n42\n", "{output:?}");
    std::fs::remove_dir_all(&place).unwrap();
}

#[test]
fn formats() {
    assert_eq!(
        says(&[ROWS], ""),
        "+---+------+--------+\n\
         | n | s    | l      |\n\
         +---+------+--------+\n\
         | 1 | a,b  | [1, 2] |\n\
         | 2 | NULL | NULL   |\n\
         +---+------+--------+\n"
    );
    assert_eq!(
        says(&["-o", "csv", "-c", ROWS], ""),
        "n,s,l\n1,\"a,b\",\"[1, 2]\"\n2,,\n"
    );
    assert_eq!(
        says(&["-o", "json", ROWS], ""),
        "[{\"n\":1,\"s\":\"a,b\",\"l\":[1,2]},{\"n\":2,\"s\":null,\"l\":null}]\n"
    );
    assert_eq!(
        says(&["--output=jsonl", ROWS], ""),
        "{\"n\":1,\"s\":\"a,b\",\"l\":[1,2]}\n{\"n\":2,\"s\":null,\"l\":null}\n"
    );
    let none = "SELECT 1 AS n WHERE false";
    assert_eq!(says(&["-o", "csv", none], ""), "n\n");
    assert_eq!(says(&["-o", "json", none], ""), "[]\n");
    assert_eq!(says(&["-o", "jsonl", none], ""), "");
    assert_eq!(
        says(
            &[
                "--max-rows",
                "1",
                "SELECT * FROM generate_series(1, 30) t(n)"
            ],
            ""
        ),
        "+---+\n| n |\n+---+\n| 1 |\n+---+\n1 of 30 rows\n"
    );
}

#[test]
fn scripts_and_files() {
    let directory = Directory::new("scripts");
    let parquet = directory.file("t.parquet");
    let script = directory.file("a.sql");
    std::fs::write(&script, ".output csv\nSELECT SUM(n) AS s FROM t").unwrap();
    let input = format!(
        "CREATE TABLE t AS SELECT * FROM generate_series(1, 1000) g(n); -- one; two\n\
         COPY t TO '{parquet}' STORED AS PARQUET;\n\
         .output csv\n\
         SELECT COUNT(*) AS c,\n  '\n.x;' AS x FROM t;\n\
         .read {script}\n"
    );
    let all = says(&["-o", "csv"], &input);
    assert_eq!(all, "count\n1000\nc,x\n1000,\"\n.x;\"\ns\n500500\n");
    let file = format!("SELECT MAX(n) AS m FROM '{parquet}'");
    assert_eq!(
        says(&["-o", "csv", "-c", &file, "-c", &file], ""),
        "m\n1000\nm\n1000\n"
    );
    assert_eq!(
        says(
            &[
                "-o",
                "csv",
                "-c",
                "CREATE TABLE t AS SELECT 2 AS n",
                "-f",
                &script
            ],
            ""
        ),
        "s\n2\n"
    );
}

#[test]
fn failures() {
    let fails = |arguments: &[&str], input: &str, status: i32, message: &str| {
        let output = run(arguments, input);
        let errors = text(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(status),
            "{arguments:?}: {errors}"
        );
        assert!(errors.contains(message), "{arguments:?}: {errors}");
        text(&output.stdout)
    };
    fails(&["SELECT * FROM missing"], "", 1, "missing");
    fails(&["--nope"], "", 2, "--nope");
    fails(&["--memory-limit", "lots"], "", 2, "lots");
    fails(&["-d", "/dev/null", "SELECT 1"], "", 1, "is a file");
    fails(&["-f", "/no/such/file.sql"], "", 1, "/no/such/file.sql");
    fails(&[], ".nope", 1, ".nope");
    fails(&["--timeout", "0.2", ENDLESS], "", 1, "time limit");
    // Nothing after the first failure runs.
    let out = fails(
        &["-o", "csv"],
        "SELECT 1 AS a; SELECT x; SELECT 2 AS b;",
        1,
        "x",
    );
    assert_eq!(out, "a\n1\n");
}

const ENDLESS: &str = "SELECT COUNT(*) FROM generate_series(1, 1000000) a(x), \
                       generate_series(1, 1000000) b(y) WHERE (x * y) % 7 < 3";

#[test]
fn timing_plans_and_profiles() {
    let output = run(&["--timing", "SELECT 1"], "");
    assert!(text(&output.stderr).starts_with("1 row, "));
    let plan = says(
        &["EXPLAIN SELECT SUM(n) FROM generate_series(1, 9) t(n)"],
        "",
    );
    assert!(plan.contains("AggregateExec"), "{plan}");
    assert!(
        plan.ends_with("device: cpu (chosen when the connection was opened)\n"),
        "{plan}"
    );
    let directory = Directory::new("profiles");
    let file = directory.file("p.json");
    says(
        &[],
        &format!(".profile {file}\nSELECT SUM(n) FROM generate_series(1, 9) t(n);"),
    );
    let profile = std::fs::read_to_string(&file).unwrap();
    assert!(profile.contains("cuberel-query-v1"), "{profile}");
}

/// Whoever reads the output may stop early, as `head` does.
#[test]
fn a_closed_pipe_is_no_error() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cuberel"))
        .args(["--device", "cpu", "-o", "csv"])
        .arg("SELECT * FROM generate_series(1, 10000000)")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(text(&output.stderr), "");
}

/// Ctrl-C ends a running statement, and the command with it.
#[cfg(unix)]
#[test]
fn interrupt() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cuberel"))
        .args(["--device", "cpu", "-o", "csv", "SELECT 1 AS a", ENDLESS])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // It listens once the first statement is done.
    let mut first = [0; 4];
    child
        .stdout
        .as_mut()
        .unwrap()
        .read_exact(&mut first)
        .unwrap();
    assert_eq!(&first, b"a\n1\n");
    std::thread::sleep(std::time::Duration::from_millis(500));
    let killed = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(130), "{output:?}");
    assert!(text(&output.stderr).contains("interrupted"), "{output:?}");
}

/// A session on a terminal: prompt, a statement over two lines, a mistake and
/// a Ctrl-C that do not end it, and commands. `script` gives it the terminal.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn prompt() {
    let directory = Directory::new("prompt");
    let command = format!("{} --device cpu --threads 2", env!("CARGO_BIN_EXE_cuberel"));
    let mut script = Command::new("script");
    #[cfg(target_os = "macos")]
    script.args(["-q", "/dev/null", "sh", "-c", &command]);
    #[cfg(target_os = "linux")]
    script.args(["-q", "-c", &command, "/dev/null"]);
    let mut child = script
        // Its history goes there.
        .env("HOME", &directory.0)
        .env("TERM", "xterm")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut shown = String::new();
    let endless = format!("{ENDLESS};\n");
    for (typed, waits) in [
        ("SELECT 40\n", "cuberel> "),
        (" + 2 AS answer;\n", "...> "),
        ("SELECT nope;\n", "cuberel> "),
        (&endless, "cuberel> "),
        // Ctrl-C, once the time that the statement has run is shown.
        ("\x03", " s"),
        (".timing on\n", "cuberel> "),
        ("SELECT 'still here' AS s;\n", "cuberel> "),
        (".quit\n", "cuberel> "),
    ] {
        // What is typed before the prompt appears may be thrown away.
        let seen = shown.len();
        while !shown[seen..].contains(waits) {
            let mut bytes = [0; 4096];
            let read = output.read(&mut bytes).unwrap();
            assert!(read > 0, "ended early:\n{shown}");
            shown += &String::from_utf8_lossy(&bytes[..read]);
        }
        input.write_all(typed.as_bytes()).unwrap();
    }
    let mut rest = Vec::new();
    output.read_to_end(&mut rest).unwrap();
    shown += &String::from_utf8_lossy(&rest);
    assert!(child.wait().unwrap().success(), "{shown}");
    for part in [
        "Type .help",
        "| 42     |",
        "Error: ",
        "interrupted",
        "| still here |",
        "1 row, ",
    ] {
        assert!(shown.contains(part), "{part} is not in\n{shown}");
    }
    let history = std::fs::read_to_string(directory.0.join(".cuberel_history")).unwrap();
    assert!(history.contains("AS answer;"), "{history}");
}
