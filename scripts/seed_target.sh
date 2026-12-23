#!/bin/sh
# Copy the compiled dependencies of another worktree into this one, so that the
# first build here compiles only this crate.
#
# Usage: scripts/seed_target.sh [profile directory, by default ci]
#
# The copy shares its blocks with the original (APFS clones, or reflinks on
# Linux), so it takes almost no disk space until files change. Cargo rebuilds
# whatever does not match, such as after a change of Cargo.lock.
set -eu

profile=${1:-ci}
here=$(git rev-parse --show-toplevel)
to=$here/target/$profile
if [ -e "$to" ]; then
  echo "$to exists; nothing to do" >&2
  exit 0
fi

# The most recently built one whose Cargo.lock is the same, else the most recent.
from=
same=
IFS='
'
for tree in $(git worktree list --porcelain | sed -n 's/^worktree //p'); do
  dir=$tree/target/$profile
  [ "$tree" != "$here" ] && [ -d "$dir/deps" ] && [ -d "$dir/.fingerprint" ] || continue
  if cmp -s "$tree/Cargo.lock" "$here/Cargo.lock"; then lock=1; else lock=0; fi
  if [ -z "$from" ] || [ "$lock" -gt "$same" ] ||
    { [ "$lock" -eq "$same" ] && [ "$dir/deps" -nt "$from/deps" ]; }; then
    from=$dir
    same=$lock
  fi
done
if [ -z "$from" ]; then
  echo "no other worktree has target/$profile" >&2
  exit 1
fi

# Modification times must survive, or Cargo rebuilds everything.
copy() {
  if [ "$(uname)" = Darwin ]; then cp -c -p -R "$1" "$2"; else cp --reflink=auto -p -R "$1" "$2"; fi
}
mkdir -p "$here/target"
part=$here/target/.seed-$profile
rm -rf "$part"
mkdir "$part"
for name in .fingerprint build deps; do
  [ ! -d "$from/$name" ] || copy "$from/$name" "$part/$name"
done
mv "$part" "$to"
echo "copied $from"
