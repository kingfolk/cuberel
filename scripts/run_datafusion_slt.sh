#!/usr/bin/env bash
# Run DataFusion's own SQL tests with the adapter registered
# (docs/differential-tests.md). FEATURES selects the Cargo features, by default
# the CubeCL CPU runtime, and Metal as well on a Mac, with Parquet files.
set -euo pipefail
cd "$(dirname "$0")/.."

version=$(sed -n 's/^datafusion = { version = "=\([^"]*\)".*/\1/p' Cargo.toml)
checkout=$PWD/target/datafusion-$version
if [ ! -e "$checkout/complete" ]; then
  rm -rf "$checkout"
  git -c advice.detachedHead=false clone --quiet --depth 1 --filter=blob:none --sparse \
    --branch "$version" https://github.com/apache/datafusion.git "$checkout"
  git -C "$checkout" sparse-checkout set datafusion/sqllogictest datafusion/core/tests/data
  git -C "$checkout" submodule --quiet update --init --depth 1 testing parquet-testing
  touch "$checkout/complete"
fi

features=parquet
[ "$(uname)" = Darwin ] && features=parquet,metal
CUBEREL_SLT_DIR=$checkout/datafusion/sqllogictest \
  cargo test --locked --profile ci --features "${FEATURES:-$features}" \
  --test datafusion_slt -- --nocapture
