#!/usr/bin/env bash
# Runs every check CI runs on a change, in CI's order, and stops at the first
# that fails: formatting, clippy, the tests, the license and advisory check,
# and the check of the Markdown in docs/. Run it before every commit:
#   tools/check.sh
# With names, it runs only those parts: tools/check.sh format clippy. CI runs
# each part by its name, so every part is here, and in no workflow.
#
# Needs the build's toolchain, cargo-deny and forge-docs (docs/development.md);
# tools/fetch-deps.sh must have run. The release packages are not built here:
# tools/docker-build.sh and forge's release/build-macos.sh make those.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "check: $*" >&2; "$@"; }
format() { step cargo fmt --all --check; }
clippy() { step cargo clippy --workspace --all-targets --locked -- -D warnings; }
tests() {
  step cargo test --workspace --locked
}
licenses() { step cargo deny check; }
markdown() { step forge-docs check .; }

parts=(format clippy tests licenses markdown)
if (($# == 0)); then set -- "${parts[@]}"; fi
for part in "$@"; do
  [[ " ${parts[*]} " == *" $part "* ]] || { echo "check: '$part' is not one of: ${parts[*]}" >&2; exit 2; }
done
for part in "$@"; do "$part"; done
echo "check: all passed ($*)" >&2
