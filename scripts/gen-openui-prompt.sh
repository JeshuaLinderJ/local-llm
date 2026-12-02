#!/usr/bin/env bash
# Regenerate assets/openui-lang.md from the official OpenUI component library.
#
# The prompt is the one OpenUI ships for the `openuiChatLibrary` in
# `inlineMode` (a chat host that renders fenced ```openui-lang blocks), with a
# short preamble that tells a local model running inside OpenCode when to use
# it. `local-llm openui install` copies this file into an OpenCode skill.
#
# Pinned so the output is reproducible. Bump the versions deliberately and
# re-run the test suite: the rendered component signatures change with them.
#
# Requires: node + npm, network access. Writes only a temp dir and the asset.
set -euo pipefail

CLI_VERSION="0.6.3"
UI_VERSION="0.20.2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/assets/openui-lang.md"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cd "$WORK"
printf '{"name":"openui-gen","private":true,"type":"module"}\n' > package.json
npm install --no-audit --no-fund --loglevel=error \
  "@openuidev/cli@${CLI_VERSION}" "@openuidev/react-ui@${UI_VERSION}"

cat > entry.ts <<'TS'
export { openuiChatLibrary as library } from "@openuidev/react-ui";
import { openuiChatPromptOptions } from "@openuidev/react-ui";

export const promptOptions = {
  ...openuiChatPromptOptions,
  inlineMode: true,
  preamble:
    "You are the OpenUI generative-UI assistant running on a local model inside OpenCode. " +
    "When the user asks for a visual interface — a dashboard, chart, form, table, card, report, " +
    "page, or mockup — answer with OpenUI Lang (thesysdev/openui) inside one ```openui-lang " +
    "fenced block. Never answer UI requests with HTML, JSX, Markdown tables, or JSON. Every " +
    "program's first statement is `root = Card([...])`; use only the components defined below. " +
    "Keep prose outside the fenced block to one short sentence. If the request is not about a UI, " +
    "answer normally and do not emit OpenUI Lang.",
};
TS

npx openui generate entry.ts -o prompt.txt --no-interactive --no-telemetry
mkdir -p "$(dirname "$OUT")"
cp prompt.txt "$OUT"
echo "wrote $OUT ($(wc -c < "$OUT") bytes, $(wc -l < "$OUT") lines)"
