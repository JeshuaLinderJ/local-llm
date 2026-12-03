"""Dashboard smoke + interaction tests with a fake Ctx (no engine is touched)."""
import asyncio

from textual.widgets import Static

from lltui.dashboard import Dashboard, EngineCard, LogScreen, ModelPicker
from lltui.status import Ctx

ENGINES = {
    "mtplx": {"label": "MTPLX", "port": 8007},
    "rapid-mlx": {"label": "Rapid-MLX", "port": 8000},
    "omlx": {"label": "oMLX", "port": 8790},
    "mlx": {"label": "MLX-LM", "port": 8080},
    "lmstudio": {"label": "LM Studio", "port": 1234},
    "ollama": {"label": "Ollama", "port": 11434},
}


def make_ctx(tmp_path, up=("mtplx",)):
    calls: list[tuple] = []

    def start(engine, model=None, ctx=None):
        calls.append(("start", engine, model))
        return 0

    def stop(engine):
        calls.append(("stop", engine))
        return True

    ctx = Ctx(
        engines=ENGINES,
        home=tmp_path,
        logs_dir=tmp_path / "logs",
        models=lambda: [],
        healthy=lambda engine: engine in up,
        served=lambda engine: [{"id": f"{engine}-model"}] if engine in up else [],
        state=lambda engine: None,
        start=start,
        stop=stop,
    )
    return ctx, calls


def run_async(coro):
    return asyncio.run(coro)


def test_six_cards_render_states_and_badges(tmp_path):
    ctx, _ = make_ctx(tmp_path, up=("mtplx", "lmstudio"))

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(app.query(EngineCard)) == 6
            mtp = app.query_one("#card-mtplx #card-title", Static).render()
            lm = app.query_one("#card-lmstudio #card-rates", Static).render()
            om = app.query_one("#card-omlx #card-title", Static).render()
            assert "UP" in str(mtp)
            assert "unavailable" in str(lm)
            assert "DOWN" in str(om)

    run_async(scenario())


def test_s_starts_a_down_engine_exactly_once(tmp_path):
    ctx, calls = make_ctx(tmp_path, up=())

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app.set_focus(app.query_one("#card-omlx", EngineCard))
            await pilot.press("s")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == [("start", "omlx", None)]
            # a second press while the first action is still marked busy is a no-op
            app._busy = True
            app.action_toggle_engine()
            assert calls == [("start", "omlx", None)]

    run_async(scenario())


def test_s_stops_an_engine_that_is_up(tmp_path):
    ctx, calls = make_ctx(tmp_path, up=("mtplx",))

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app.set_focus(app.query_one("#card-mtplx", EngineCard))
            await pilot.press("s")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == [("stop", "mtplx")]

    run_async(scenario())


def test_l_opens_log_modal_and_escape_dismisses(tmp_path):
    ctx, _ = make_ctx(tmp_path, up=("mtplx",))

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app.set_focus(app.query_one("#card-mtplx", EngineCard))
            await pilot.press("l")
            await pilot.pause()
            assert isinstance(app.screen, LogScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, LogScreen)

    run_async(scenario())


def test_m_opens_model_picker_and_a_choice_starts_that_model(tmp_path):
    ctx, calls = make_ctx(tmp_path, up=())

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.press("m")
            await pilot.pause()
            assert isinstance(app.screen, ModelPicker)
            await pilot.press("escape")
            await pilot.pause()
            app._model_picked(("omlx", "some-model"))
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == [("start", "omlx", "some-model")]

    run_async(scenario())


def test_tab_moves_focus_to_the_next_card(tmp_path):
    ctx, _ = make_ctx(tmp_path, up=())

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app.set_focus(app.query_one("#card-mtplx", EngineCard))
            await pilot.press("tab")
            await pilot.pause()
            assert app.focused is app.query_one("#card-rapid-mlx", EngineCard)

    run_async(scenario())


def test_picking_an_already_served_model_does_not_start_it_again(tmp_path):
    ctx, calls = make_ctx(tmp_path, up=("omlx",))

    async def scenario():
        app = Dashboard(ctx)
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app._model_picked(("omlx", "omlx-model"))
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == []

    run_async(scenario())
