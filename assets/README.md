# assets

`openui-lang.md` is the system prompt OpenUI's own CLI generates for
`@openuidev/react-ui`'s `openuiChatLibrary` in inline mode, plus a short
preamble that tells a local model when to use it.

Do not edit it by hand. Regenerate with:

```sh
scripts/gen-openui-prompt.sh
```

`local-llm openui install` wraps it in an OpenCode skill at
`~/.config/opencode/skills/openui/SKILL.md`. The skill is only loaded when a
session needs it, so the ~14k-token prompt is not paid on every request.
