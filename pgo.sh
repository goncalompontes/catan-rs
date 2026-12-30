#!/bin/bash
# Profile-guided build, a few percent faster. Needs: rustup component add llvm-tools
cd "$(dirname "$0")"; set -e
D=$(mktemp -d); T=$(find "$(rustc --print sysroot)" -name llvm-profdata | head -1)
[ -n "$T" ] || { echo "run: rustup component add llvm-tools"; exit 1; }
RUSTFLAGS="-C target-cpu=native -Cprofile-generate=$D" cargo build --release --target-dir target/pgo
target/pgo/release/catan tick boards/mesa.txt >/dev/null; target/pgo/release/catan selftest --games 200 >/dev/null
"$T" merge -o "$D/m.profdata" "$D"/*.profraw
RUSTFLAGS="-C target-cpu=native -Cprofile-use=$D/m.profdata" cargo build --release
