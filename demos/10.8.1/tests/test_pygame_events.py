from types import SimpleNamespace

from mep_routing.ui.pygame_events import WorkbenchEventAdapter


def test_pending_auto_placement_updates_run_and_records_auto_marker_once():
    events = []
    app = SimpleNamespace(
        auto_placement_mode_idx=2,
        routing_controller=SimpleNamespace(
            auto_place=lambda: events.append("place"),
            solve_installations=lambda: ([('Bath', [])], "Success", 7.0, 12),
        ),
        ui_facade=SimpleNamespace(record_current_solution=(
            lambda routes, elapsed, label, color: events.append((label, elapsed))
        )),
    )
    adapter = WorkbenchEventAdapter(app, screen=None, initial_run=([], "Initial", 0.0, 0))

    adapter.run_pending_auto_placement()
    adapter.run_pending_auto_placement()

    assert adapter.state.needs_auto_placement is False
    assert adapter.state.routes == [('Bath', [])]
    assert events == ["place", ("Auto", 7.0)]


def test_spacing_drag_solves_latest_value_once_per_event_batch(monkeypatch):
    import pygame
    weight = [0]
    solved = []
    def set_weight(_name, x):
        changed = weight[0] != x
        weight[0] = x
        return changed
    app = SimpleNamespace(
        auto_placement_mode_idx=0,
        commands=SimpleNamespace(set_spacing_from_slider_x=set_weight),
        routing_controller=SimpleNamespace(solve_installations=lambda: (
            solved.append(weight[0]) or [], "Success", 1, 0)),
    )
    adapter = WorkbenchEventAdapter(app, None, ([], "Ready", 0, 0))
    adapter.state.panel_interaction = type(adapter.state.panel_interaction)("spacing_weight_mm")
    motion = [pygame.event.Event(pygame.MOUSEMOTION, pos=(x, 0)) for x in (25, 70, 90)]
    monkeypatch.setattr(pygame.event, "get", lambda: motion)
    adapter.process()
    assert solved == [90]
    motion[:] = motion[-1:]
    adapter.process()
    assert solved == [90]


def test_machine_selector_click_only_solves_for_runtime_invalidation():
    calls = []
    app = SimpleNamespace(
        auto_placement_mode_idx=0,
        ui_facade=SimpleNamespace(
            handle_cli_return_toggle_click=lambda _pos: False,
            handle_solver_dropdown_click=lambda _pos: (False, False, None),
            handle_machine_selector_click=lambda _pos: (True, False),
        ),
        routing_controller=SimpleNamespace(
            solve_installations=lambda: calls.append("solve") or ([], "OK", 0.0, 0),
        ),
    )
    adapter = WorkbenchEventAdapter(app, screen=None, initial_run=([], "Initial", 0.0, 0))

    adapter._left_down((25, 548))
    assert calls == []

    app.ui_facade.handle_machine_selector_click = lambda _pos: (True, True)
    adapter._left_down((25, 548))
    assert calls == ["solve"]
