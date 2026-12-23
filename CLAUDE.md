# Working on cuberel

[README](README.md#work-on-it) has the commands, [docs/README.md](docs/README.md)
the documents, and [compiler.md](docs/design/compiler.md) the layers of the code.

## Build and test

- In a new worktree, run `scripts/seed_target.sh` first. Otherwise the first
  build compiles every dependency again.
- Use `--profile ci` and always the same features, on a Mac
  `--features cpu,metal,cli`. Another set of features or another profile
  compiles the dependencies again.
- While you work, run only what the change affects:
  `cargo test --locked --profile ci --features cpu,metal,cli --test all -- datafusion_strings::`
  takes one file of `tests/`, and `--lib` the unit tests. Run everything once,
  before you open the pull request.
- List a new file of `tests/` in `tests/all.rs`.
- Before you push, run what the `lint` job of
  [ci.yml](.github/workflows/ci.yml) runs. After a change to the SQL
  capabilities, run `python3 scripts/sql_matrix.py`.
- CI has no usable GPU. Run `scripts/test_metal.sh` on a Mac before you merge a
  change to device code.

## Measure

- To try an idea, build with `--profile quick`: it recompiles in seconds. Some
  queries run slower than with `--release`, so build both sides of a comparison
  with it. Numbers in a document or a pull request come from `--release`.
- Do not time anything while a build or a test runs on the same machine.
- Read [the method](docs/experiments/benchmark-method.md) before a comparison.

## Wait

- Start a long command in the background and go on with something else. Its end
  is reported to you, so do not poll it with `sleep`.
- The `metal` job only compiles, on Linux. The tests on a Mac run once a day in
  [mac.yml](.github/workflows/mac.yml); a cancelled run there means that GitHub
  had no Mac.
