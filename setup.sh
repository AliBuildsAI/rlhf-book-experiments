#!/usr/bin/env bash
# Download Nathan Lambert's RLHF Book code at the exact version these experiments used,
# and lock the package versions (his repo doesn't ship a lockfile).
set -euo pipefail
cd "$(dirname "$0")"
git clone https://github.com/natolambert/rlhf-book.git
git -C rlhf-book checkout --quiet d491ccfa272cdd6ee836793686fd10c48d3a78e8
cp uv.lock rlhf-book/code/uv.lock
echo "Ready. Nathan's code is in rlhf-book/code"
