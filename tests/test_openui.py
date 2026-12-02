"""OpenUI wiring: the vendored prompt, its OpenCode skill, and the viewer."""
import json
from types import SimpleNamespace


def test_prompt_asset_is_openui_instructions(llm):
    text = llm.openui_prompt()
    assert text.startswith("You are the OpenUI generative-UI assistant")
    assert "## Syntax Rules" in text
    assert "## Inline Mode" in text
    assert "root = Card" in text


def test_install_creates_skill_and_command(llm):
    results = llm.install_openui()
    assert {state for _, state in results} == {"installed"}
    assert llm.OPENUI_SKILL == llm.HOME / ".config/opencode/skills/openui/SKILL.md"
    assert llm.OPENUI_COMMAND == llm.HOME / ".config/opencode/commands/openui.md"

    skill = llm.OPENUI_SKILL.read_text()
    assert skill.startswith("---\nname: openui\n")
    assert "description:" in skill
    assert llm.OPENUI_MARKER in skill
    assert skill.endswith(llm.openui_prompt())

    command = llm.OPENUI_COMMAND.read_text()
    assert "$ARGUMENTS" in command
    assert llm.OPENUI_MARKER in command

    # a second run is a no-op, not a rewrite
    assert {state for _, state in llm.install_openui()} == {"unchanged"}


def test_install_refuses_hand_written_skill(llm):
    llm.OPENUI_SKILL.parent.mkdir(parents=True)
    llm.OPENUI_SKILL.write_text("my own skill\n")
    states = dict(llm.install_openui())
    assert states[llm.OPENUI_SKILL].startswith("kept")
    assert llm.OPENUI_SKILL.read_text() == "my own skill\n"
    # --force is the explicit override
    llm.install_openui(force=True)
    assert llm.OPENUI_MARKER in llm.OPENUI_SKILL.read_text()


def test_remove_only_deletes_generated_files(llm):
    llm.install_openui()
    foreign = llm.OPENUI_COMMAND.parent / "keep.md"
    foreign.write_text("hand written\n")
    removed = llm.remove_openui()
    assert set(removed) == {llm.OPENUI_SKILL, llm.OPENUI_COMMAND}
    assert not llm.OPENUI_SKILL.exists()
    assert not llm.OPENUI_COMMAND.exists()
    assert foreign.exists()


def test_sync_installs_openui(llm):
    llm.CONFIG.parent.mkdir(parents=True)
    llm.CONFIG.write_text(json.dumps({"model": "keep"}))
    assert llm.cmd_sync(None) == 0
    assert llm.OPENUI_SKILL.is_file()
    assert llm.OPENUI_COMMAND.is_file()


def test_status_reports_installed(llm, capsys):
    llm.install_openui()
    assert llm.cmd_openui(SimpleNamespace(openui_action="status")) == 0
    out = capsys.readouterr().out
    assert "skill" in out and "command" in out and "installed" in out


def test_render_strips_fence_and_embeds_response(llm, tmp_path):
    src = tmp_path / "ui.txt"
    src.write_text("here:\n```openui-lang\nroot = Card([])\n```\n")
    out = tmp_path / "view.html"
    args = SimpleNamespace(file=str(src), out=str(out))
    assert llm.cmd_openui_render(args) == 0
    html = out.read_text()
    assert "@openuidev/browser-bundle@0.2.4" in html
    assert '"root = Card([])"' in html
    assert "```" not in html


def test_render_without_input_is_a_paste_viewer(llm, tmp_path, monkeypatch):
    class FakeStdin:
        def isatty(self):
            return True

    monkeypatch.setattr(llm.sys, "stdin", FakeStdin())
    out = tmp_path / "paste.html"
    args = SimpleNamespace(file=None, out=str(out))
    assert llm.cmd_openui_render(args) == 0
    assert "const response = null;" in out.read_text()
