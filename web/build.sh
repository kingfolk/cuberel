#!/bin/sh
# Build the page into web/dist. See docs/web.md for what it needs.
set -eu
cd "$(dirname "$0")/.."
target=${CARGO_TARGET_DIR:-target}
RUSTFLAGS="${RUSTFLAGS:-} --cfg getrandom_backend=\"wasm_js\" -C target-feature=+simd128" \
    cargo build --locked --package cuberel-web --profile web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --remove-name-section --out-dir web/dist \
    "$target/wasm32-unknown-unknown/web/cuberel_web.wasm"
cp web/index.html web/demo.html web/worker.js web/storage.js web/npm/* web/dist/
