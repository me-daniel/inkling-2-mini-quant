#!/bin/sh
# Pending patch 0012 (perplexity --parse-special): chat-template role tokens become single tokens only with the flag.
# Fails without the patch (unknown argument). Uses BIN (default the pending worktree's build) and any Inkling GGUF.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=${BIN:-vendor/llama.cpp-vg/build/bin}; MODEL=${MODEL:-models/m0rk-A.gguf}
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
for i in 1 2 3 4 5 6 7 8; do printf '<|message_user|>'; done > "$t/x.txt"
n() { "$BIN/llama-perplexity" -m "$MODEL" -f "$t/x.txt" -c 64 -ngl 0 "$@" 2>&1 | sed -n 's/.*tokenizes to only \([0-9]*\) tokens.*/\1/p'; }
plain=$(n); special=$(n --parse-special)
echo "plain $plain, parse-special $special"
[ -n "$special" ] && [ -n "$plain" ] && [ "$special" -le 9 ] && [ "$plain" -gt "$special" ] && echo OK || { echo FAIL; exit 1; }
