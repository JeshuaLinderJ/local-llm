"""Textual dashboard for `local-llm tui`.

All blocking work (HTTP probes, ps, log reads) runs on worker threads; the
Textual event loop only receives finished `EngineStatus` objects.
"""
from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Header, Input, RichLog, Sparkline, Static

from .status import Ctx, EngineStatus, probe_all

_NO_AGGREGATE = {"lmstudio", "ollama"}


def _fmt(value, unit: str = "") -> str:
    if isinstance(value, (int, float)):
        return f"{value:.1f}{unit}"
    return "—"


def _int(value) -> str:
    return f"{int(value):,}" if isinstance(value, int) else "—"


class EngineCard(VerticalScroll, can_focus=True):
    """One engine: state, model, rates, provenance, sparkline."""

    DEFAULT_CSS = """
    EngineCard {
        height: 7;
        border: round $surface;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    EngineCard:focus {
        border: round $accent;
        background: $boost;
    }
    EngineCard Static { height: 1; }
    EngineCard Sparkline { height: 1; }
    """

    def __init__(self, engine: str, label: str, port: int, **kw):
        super().__init__(**kw)
        self.engine = engine
        self.label = label
        self.port = port
        self.status: EngineStatus | None = None
        self._action: str | None = None

    def compose(self) -> ComposeResult:
        yield Static(id="card-title")
        yield Static(id="card-model")
        yield Static(id="card-rates")
        yield Static(id="card-detail")
        yield Sparkline([], id="card-spark")

    def on_mount(self) -> None:
        self._paint(None, [])

    def set_action(self, text: str | None) -> None:
        self._action = text
        self._paint(self.status, [])

    def update_status(self, status: EngineStatus, history: list[float]) -> None:
        self.status = status
        self._action = None
        self._paint(status, history)

    def _paint(self, status: EngineStatus | None, history: list[float]) -> None:
        if status is None:
            self.query_one("#card-title", Static).update(
                f"○ [b]{self.label:<12}[/b] :{self.port:<6} [dim]…[/dim]")
            self.query_one("#card-model", Static).update("")
            self.query_one("#card-rates", Static).update("")
            self.query_one("#card-detail", Static).update("")
            return

        dot = "[green]●[/green]" if status.up else "[dim]○[/dim]"
        state = "UP" if status.up else "DOWN"
        extra = ""
        if status.rss_gb is not None:
            extra = f"  {status.rss_gb:.1f}GB"
        if status.owned_by_app:
            extra += "  [yellow][app-owned][/yellow]"
        if self._action:
            state = self._action
        title = f"{dot} [b]{status.label:<12}[/b] :{status.port:<6} {state}{extra}"

        if status.up and status.models:
            model = status.models[0]
            more = f" [dim]+{len(status.models) - 1}[/dim]" if len(status.models) > 1 else ""
            model_line = f"  {model}{more}"
        elif status.up:
            model_line = "  [dim]no model loaded[/dim]"
        else:
            model_line = (f"  [dim]{len(status.models)} models — press m to pick[/dim]"
                          if status.models else "  [dim]—[/dim]")

        rate = status.rate
        if not status.up:
            rates = "  [dim]t/s —   ttft —[/dim]"
            detail = "  [dim]—[/dim]"
        elif status.engine in _NO_AGGREGATE:
            rates = "  [dim]t/s unavailable (no aggregate endpoint)[/dim]"
            detail = "  [dim]—[/dim]"
        else:
            live = rate.live_tps
            rates = (f"  live {_fmt(live, ' t/s')}   last {_fmt(rate.last_tps, ' t/s')}"
                     f"   ttft {_fmt(rate.ttft, 's')}")
            badge = (f"[{rate.source}]" if rate.source != "none" else "[—]")
            if rate.source != "none":
                badge += f" [dim]{rate.confidence}[/dim]"
            detail = (f"  ctx {_int(rate.ctx)}   gen {_int(rate.gen)}   "
                      f"thermal {rate.thermal or '—'}   {badge}")

        self.query_one("#card-title", Static).update(title)
        self.query_one("#card-model", Static).update(model_line)
        self.query_one("#card-rates", Static).update(rates)
        self.query_one("#card-detail", Static).update(detail)
        spark = self.query_one("#card-spark", Sparkline)
        spark.data = [v for v in history[-60:] if isinstance(v, (int, float))]


def _tail_text(path: Path, lines: int = 200, cap: int = 128 * 1024) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - cap))
            data = fh.read()
        if size > cap:
            nl = data.find(b"\n")
            data = data[nl + 1:] if nl >= 0 else b""
        return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return ""


class LogScreen(ModalScreen):
    """Last 200 lines of one engine log, with an optional 1 s follow."""

    BINDINGS = [
        Binding("escape", "dismiss", "close"),
        Binding("f", "toggle_follow", "follow"),
    ]

    DEFAULT_CSS = """
    LogScreen { align: center middle; }
    LogScreen #log-box {
        width: 92%; height: 88%; border: round $accent; background: $surface;
        padding: 0 1;
    }
    LogScreen #log-title { height: 1; }
    """

    def __init__(self, engine: str, path: Path):
        super().__init__()
        self.engine = engine
        self.path = path
        self.follow = True

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="log-box"):
            yield Static(id="log-title")
            yield RichLog(id="log", wrap=False, markup=False)

    def on_mount(self) -> None:
        self._refresh()
        self.set_interval(1.0, self._refresh)

    def _refresh(self) -> None:
        title = f"{self.engine}  {self.path}"
        title += "  follow ON" if self.follow else "  follow OFF  (f)"
        self.query_one("#log-title", Static).update(title)
        if not self.follow:
            return
        text = _tail_text(self.path)
        log = self.query_one("#log", RichLog)
        log.clear()
        if text:
            log.write(text)
        else:
            log.write(f"no log yet: {self.path}")

    def action_toggle_follow(self) -> None:
        self.follow = not self.follow
        self._refresh()


class ModelPicker(ModalScreen):
    """Filterable model table. Enter resolves to (engine, model name)."""

    BINDINGS = [Binding("escape", "dismiss", "close")]

    DEFAULT_CSS = """
    ModelPicker { align: center middle; }
    ModelPicker #picker {
        width: 90%; height: 80%; border: round $accent; background: $surface;
        padding: 0 1;
    }
    ModelPicker Input { dock: top; }
    ModelPicker DataTable { height: 1fr; }
    """

    def __init__(self, models: list, preferred_engine: str | None = None):
        super().__init__()
        self.models = models
        self.preferred_engine = preferred_engine
        self._rows: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="picker"):
            yield Input(placeholder="filter models…", id="filter")
            yield DataTable(id="table")

    def on_mount(self) -> None:
        table = self.query_one("#table", DataTable)
        table.add_columns("engine", "model", "size", "ctx")
        table.cursor_type = "row"
        self._fill("")

    def _fill(self, needle: str) -> None:
        table = self.query_one("#table", DataTable)
        table.clear()
        self._rows = []
        needle = needle.strip().lower()
        rows = []
        for m in self.models:
            engine = getattr(m, "engine", "") or ""
            name = getattr(m, "name", "") or ""
            hay = f"{engine} {name} {getattr(m, 'repo', '')}".lower()
            if needle and needle not in hay:
                continue
            rank = 0 if engine == self.preferred_engine else 1
            rows.append((rank, engine, name, getattr(m, "size", 0), getattr(m, "ctx", 0)))
        for _, engine, name, size, ctx in sorted(rows):
            table.add_row(engine, name, f"{size / 1e9:.1f}GB" if size else "—",
                          f"{int(ctx):,}" if ctx else "—")
            self._rows.append((engine, name))
        table.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        self._fill(event.value)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self._rows):
            self.dismiss(self._rows[idx])


class Dashboard(App):
    TITLE = "local-llm"
    CSS = """
    Screen { layout: vertical; }
    #cards { height: 1fr; padding: 1 1 0 1; }
    """
    BINDINGS = [
        Binding("q", "quit", "quit"),
        Binding("r", "refresh_now", "refresh"),
        Binding("s", "toggle_engine", "start/stop"),
        Binding("m", "pick_model", "models"),
        Binding("l", "show_logs", "logs"),
    ]

    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        self._history: dict[str, list[float]] = {e: [] for e in ctx.engines}
        self._probing = False
        self._busy = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="cards"):
            for engine, meta in self.ctx.engines.items():
                yield EngineCard(engine, str(meta.get("label") or engine),
                                 int(meta.get("port") or 0), id=f"card-{engine}")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_now()
        self.set_interval(self.ctx.tick, self.refresh_now)

    def refresh_now(self) -> None:
        if self._probing:
            return
        self._probing = True
        self.run_worker(self._probe_worker, thread=True, exclusive=True, group="probe")

    def _probe_worker(self) -> None:
        try:
            statuses = probe_all(self.ctx)
        except Exception:
            statuses = []
        self.call_from_thread(self._apply, statuses)

    def _apply(self, statuses: list[EngineStatus]) -> None:
        self._probing = False
        for status in statuses:
            hist = self._history.setdefault(status.engine, [])
            value = status.rate.live_tps if status.rate.in_flight else status.rate.last_tps
            if status.up and isinstance(value, (int, float)):
                hist.append(float(value))
                del hist[:-60]
            try:
                self.query_one(f"#card-{status.engine}", EngineCard).update_status(status, hist)
            except Exception:
                pass

    def _focused_card(self) -> EngineCard | None:
        focused = self.focused
        if isinstance(focused, EngineCard):
            return focused
        for engine in self.ctx.engines:
            try:
                return self.query_one(f"#card-{engine}", EngineCard)
            except Exception:
                continue
        return None

    def action_refresh_now(self) -> None:
        self.refresh_now()

    def action_toggle_engine(self) -> None:
        if self._busy:
            return
        card = self._focused_card()
        if card is None or card.status is None:
            self.refresh_now()
            return
        status = card.status
        self._busy = True
        card.set_action("stopping…" if status.up else "starting…")
        self.run_worker(lambda: self._do_toggle(status), thread=True, group="action")

    def _do_toggle(self, status: EngineStatus) -> None:
        ok = True
        try:
            if status.up:
                self.ctx.stop(status.engine)
            else:
                self.ctx.start(status.engine, None, None)
        except Exception:
            ok = False
        self.call_from_thread(self._action_done, status.engine, ok)

    def _action_done(self, engine: str, ok: bool) -> None:
        self._busy = False
        self.refresh_now()

    def action_pick_model(self) -> None:
        card = self._focused_card()
        preferred = card.engine if card else None
        try:
            models = list(self.ctx.models() or [])
        except Exception:
            models = []
        self.push_screen(ModelPicker(models, preferred), self._model_picked)

    def _model_picked(self, choice) -> None:
        if not choice:
            return
        engine, name = choice
        if self._busy:
            return
        try:
            card = self.query_one(f"#card-{engine}", EngineCard)
        except Exception:
            card = None
        if card and card.status and card.status.up and name in card.status.models:
            # Asking the supervisor to "start" the model it already serves is
            # a no-op it reports as success; say so instead of faking work.
            self.notify(f"{engine} already serves {name}")
            return
        self._busy = True
        self.run_worker(lambda: self._do_start(engine, name), thread=True, group="action")

    def _do_start(self, engine: str, name: str) -> None:
        ok = True
        try:
            self.ctx.start(engine, name, None)
        except Exception:
            ok = False
        self.call_from_thread(self._action_done, engine, ok)

    def action_show_logs(self) -> None:
        card = self._focused_card()
        if card is None:
            return
        self.push_screen(LogScreen(card.engine, self.ctx.logs_dir / f"{card.engine}.log"))


def run(ctx: Ctx) -> None:
    Dashboard(ctx).run()
