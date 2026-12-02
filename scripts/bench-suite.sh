#!/bin/sh
# Fixed local-llm bench suite: synthetic context sizes + small agent fixtures.
# Usage: scripts/bench-suite.sh [output-dir]
# Env: ENGINE, MODEL, RUNS, MAX_TOKENS
set -u

cd "$(dirname "$0")/.." || exit 1
engine="${ENGINE:-mtplx}"
model="${MODEL:-mtplx-qwen38-27b-optimized-speed-fp16}"
runs="${RUNS:-1}"
max_tokens="${MAX_TOKENS:-64}"
out="${1:-evals/results/$(date +%Y-%m-%d)}"
mkdir -p "$out" || exit 1

status=0
for tokens in 8192 32768 65536; do
    ./local-llm bench "$engine" "$model" \
        --tokens "$tokens" --runs "$runs" --max-tokens "$max_tokens" \
        --json-out "$out/synthetic-$tokens.json" || status=1
done

for fixture in tests/fixtures/bench/*.txt; do
    name=$(basename "$fixture" .txt)
    ./local-llm bench "$engine" "$model" \
        --prompt-file "$fixture" --runs "$runs" --max-tokens "$max_tokens" \
        --json-out "$out/$name.json" || status=1
done

exit "$status"
