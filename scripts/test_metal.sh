#!/bin/sh
# Every test on the native Metal device of this Mac. CI cannot run them:
# GitHub's macOS runners have no Metal 3 device.
#
# Usage: scripts/test_metal.sh [cargo test arguments]
set -eu
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Darwin ] || { echo "Metal tests need macOS" >&2; exit 2; }
exec cargo test --locked --profile ci --no-default-features \
  --features metal,datafusion --lib --tests "$@"
