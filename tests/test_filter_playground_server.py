import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import filter_playground_server as playground
import numpy as np
import pytest


def test_playground_data_are_nonnegative_and_include_zero_values():
    tracks = playground._make_tracks(7)
    for column in ("speed_mean", "speed_sd", "track_displacement"):
        values = tracks[column].to_numpy()
        assert np.isfinite(values).all()
        assert (values >= 0).all()
        assert (values == 0).any()


def test_playground_uses_selector_display_without_showing_a_notebook_widget(monkeypatch):
    seen = []
    original = playground.filters_module.Filter.display

    def display(selector, *args, **kwargs):
        seen.append(kwargs.get("show"))
        return original(selector, *args, **kwargs)

    monkeypatch.setattr(playground.filters_module.Filter, "display", display)
    response = playground._create_plot({"mode": ["2d"], "resample": ["32"], "seed": ["7"]})

    assert seen == [False]
    assert len(response["plot"]["x"]) == 32
    assert response["table"]["total"] == playground.TRACK_COUNT
    assert len(response["table"]["rows"]) == 50


def test_playground_options_reach_widget_plot_and_selection_is_preserved():
    options = {
        "mode": ["2d"], "x": ["speed_mean"], "y": ["track_displacement"],
        "resample": ["33"], "seed": ["5"], "data_seed": ["7"], "cmap": ["viridis"],
        "log": ["x"], "width": ["5"], "height": ["4"], "bins": ["7"],
        "point_size": ["4"], "alpha": ["0.4"], "marker": ["s"], "bw": ["1.7"],
        "background": ["#e0e0e0"], "grid": ["false"], "grid_color": ["#ffffff"],
        "grid_width": ["2"], "auto_apply": ["true"], "debounce_ms": ["123"],
    }
    response = playground._create_plot(options)
    plot = response["plot"]
    assert len(plot["x"]) == 33 and plot["log_x"] and not plot["log_y"]
    assert plot["size"] == [5, 4] and plot["hist_bins"] == 7
    assert plot["point_size"] == 4 and plot["scatter_alpha"] == 0.4 and plot["scatter_marker"] == "s"
    assert plot["bw_factor"] == 1.7
    assert plot["background"] == "#e0e0e0" and plot["grid"] is False
    assert plot["grid_color"] == "#ffffff" and plot["grid_width"] == 2
    assert plot["debounce_ms"] == 123

    gate = {"vertices": [[0.1, 0.1], [1, 0.1], [1, 3], [0.1, 3]]}
    changed = playground._create_plot(
        {**options, "data_seed": ["8"], "background": ["#ffffff"]},
        previous_id=response["session_id"],
        selection=gate,
    )
    assert changed["selection"] == gate
    assert changed["table"]["total"] < playground.TRACK_COUNT

    compatible = playground._create_plot(
        {**options, "log": ["true"], "data_seed": ["8"]},
        previous_id=changed["session_id"],
        selection=gate,
    )
    assert compatible["selection"] == gate

    incompatible = playground._create_plot(
        {**options, "log": ["true"]},
        previous_id=compatible["session_id"],
        selection={"vertices": [[0, 0], [1, 0], [1, 1]]},
    )
    assert incompatible["selection"] == {}
    assert incompatible["table"]["total"] == playground.TRACK_COUNT
    assert "cleared" in incompatible["message"].lower()


def test_playground_logged_fallbacks_are_visible_in_the_widget(capsys):
    response = playground._create_plot({
        "mode": ["1d"],
        "point_size": ["nan"],
        "cmap": ["Accent"],
        "background": ["not-a-color"],
        "bins": ["-1"],
    })
    plot = response["plot"]
    assert plot["point_size"] == 2.4
    assert plot["cmap"] == "rainbow"
    assert plot["background"] == "#f0f0f0"
    assert plot["hist_bins"] is None
    assert "using" in plot["notice"].lower()
    assert "ValueError" in capsys.readouterr().out
    json.dumps(response, allow_nan=False)


def test_manual_playground_keeps_pending_and_last_applied_gates(playground_api):
    def post(path, body):
        request = Request(
            f"{playground_api}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            return json.load(response)

    initial = post("/api/plot", {"options": {"mode": "1d", "auto_apply": "false"}})
    session_id = initial["session_id"]
    first = {"range": [0.1, 0.8]}
    second = {"range": [1.5, 2.5]}
    pending = post("/api/selection", {"session_id": session_id, "selection": first})
    assert pending["pending"] and pending["table"]["total"] == playground.TRACK_COUNT
    applied = post("/api/apply", {"session_id": session_id})
    assert not applied["pending"]
    assert 0 < applied["table"]["total"] < playground.TRACK_COUNT
    pending = post("/api/selection", {"session_id": session_id, "selection": second})
    assert pending["pending"] and pending["table"]["total"] == applied["table"]["total"]
    refreshed = post("/api/plot", {
        "options": {"mode": "1d", "auto_apply": "false", "grid": "false"},
        "previous_id": session_id,
        "selection": second,
    })
    assert refreshed["selection"] == second and refreshed["pending"]
    assert refreshed["table"]["total"] == applied["table"]["total"]
    with urlopen(f"{playground_api}/api/tracks?session_id={refreshed['session_id']}&page=1") as response:
        page = json.load(response)
    assert page["page"] == 1 and len(page["rows"]) == 50
    final = post("/api/apply", {"session_id": refreshed["session_id"]})
    assert not final["pending"] and final["table"]["total"] != applied["table"]["total"]


def test_stale_selection_requests_cannot_overwrite_a_newer_gate(playground_api):
    def post(path, body):
        request = Request(
            f"{playground_api}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            return json.load(response)

    initial = post("/api/plot", {"options": {"mode": "1d"}})
    session_id = initial["session_id"]
    latest = {"range": [0.2, 0.8]}
    newer = post("/api/selection", {"session_id": session_id, "selection": latest, "revision": 2})
    stale = post("/api/selection", {"session_id": session_id, "selection": {"range": [2, 3]}, "revision": 1})
    assert stale["selected_count"] == newer["selected_count"]
    assert playground.SESSIONS[session_id].selector.selection == latest


def test_playground_plot_data_comes_from_python_filter():
    response = playground._create_plot({
        "mode": ["2d"],
        "resample": ["32"],
        "seed": ["7"],
        "cmap": ["viridis"],
    })
    selector = playground.SESSIONS[response["session_id"]].selector

    assert len(response["plot"]["x"]) == 32
    assert len(response["plot"]["y"]) == 32
    assert response["plot"]["total"] == playground.TRACK_COUNT
    assert response["plot"]["cmap"] == "viridis"
    selector.set_selection({"vertices": [[-10, -10], [10, -10], [10, 10], [-10, 10]]})
    assert len(selector.ids) == playground.TRACK_COUNT


@pytest.mark.parametrize("size", ["2.4", 0, float("nan")])
def test_plot_reports_invalid_scatter_size_and_uses_a_default(size, capsys):
    selector = playground.filters_module.filter(playground._make_tracks(7), "speed_mean")
    selector.scatter_kw["size"] = size

    plot = selector._plot(log=False)
    assert plot["point_size"] == 2.4
    assert "size" in plot["notice"]
    assert "ValueError" in capsys.readouterr().out


def test_plot_retains_scatter_size_for_repeated_renders():
    selector = playground.filters_module.filter(playground._make_tracks(7), "speed_mean")
    selector.scatter_kw["size"] = 3.5

    assert selector._plot()["point_size"] == 3.5
    assert selector._plot()["point_size"] == 3.5


def test_playground_serves_continuous_colormaps_and_plot_data():
    server = playground.ThreadingHTTPServer(("127.0.0.1", 0), playground.PlaygroundHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{url}/api/colormaps") as response:
            names = json.load(response)["colormaps"]
        assert "viridis" in names and "viridis_r" in names
        assert "Accent" not in names

        with urlopen(f"{url}/api/plot?mode=1d&resample=10&cmap=viridis_r") as response:
            plot = json.load(response)["plot"]
        assert len(plot["x"]) == 10
        assert plot["cmap"] == "viridis_r"
        assert plot["palette"] == playground.filters_module._get_js_colormap("viridis_r")

        with urlopen(f"{url}/api/plot?cmap=Accent") as response:
            fallback = json.load(response)["plot"]
        assert fallback["cmap"] == "rainbow"
        assert "continuous" in fallback["notice"].lower()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def playground_api(monkeypatch):
    monkeypatch.setattr(playground, "_reload_filter_if_changed", lambda: "test-version")
    server = playground.ThreadingHTTPServer(("127.0.0.1", 0), playground.PlaygroundHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_plot_errors_include_origin_and_traceback(playground_api, monkeypatch, capsys):
    def fail(_query):
        raise TypeError("plot failed")

    monkeypatch.setattr(playground, "_create_plot", fail)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{playground_api}/api/plot")

    assert error.value.code == 400
    body = json.load(error.value)
    assert body["error"] == "TypeError: plot failed"
    assert Path(body["origin"]["file"]).name == Path(__file__).name
    assert body["origin"]["line"] == fail.__code__.co_firstlineno + 1
    assert "raise TypeError" in body["traceback"]
    assert "TypeError: plot failed" in capsys.readouterr().err


def test_syntax_error_origin_uses_invalid_source_location(playground_api, monkeypatch):
    def fail(_query):
        raise SyntaxError("invalid syntax", ("broken_filter.py", 37, 5, "bad !"))

    monkeypatch.setattr(playground, "_create_plot", fail)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{playground_api}/api/plot")

    assert error.value.code == 500
    body = json.load(error.value)
    assert body["origin"] == {"file": "broken_filter.py", "line": 37}
    assert 'File "broken_filter.py", line 37' in body["traceback"]


def test_selection_errors_include_unexpected_exception_origin(playground_api, monkeypatch):
    class BrokenWidget:
        def set_state(self, _state):
            raise AttributeError("selection failed")

    class BrokenSelector:
        _widget = BrokenWidget()
        _log_x = False
        _log_y = False

    session = playground.PlaygroundSession(
        BrokenSelector(), playground.pl.DataFrame(), playground.pl.DataFrame(), {}, "speed_mean", None, 1
    )
    monkeypatch.setattr(playground, "SESSIONS", {"session": session})
    request = Request(
        f"{playground_api}/api/selection",
        data=json.dumps({"session_id": "session", "selection": {}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.code == 500
    body = json.load(error.value)
    assert body["error"] == "AttributeError: selection failed"
    assert Path(body["origin"]["file"]).name == Path(__file__).name
    assert body["origin"]["line"] == BrokenWidget.set_state.__code__.co_firstlineno + 1
    assert "raise AttributeError" in body["traceback"]


@pytest.mark.parametrize(
    "origin,allowed",
    [
        ("http://127.0.0.1:5500", True),
        ("http://localhost:5500", True),
        ("http://[::1]:5500", True),
        ("https://example.com", False),
        ("http://localhost.example.com", False),
        ("null", False),
    ],
)
def test_error_details_are_only_readable_by_local_browser_origins(playground_api, origin, allowed):
    request = Request(f"{playground_api}/api/plot?mode=bad", headers={"Origin": origin})
    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.headers.get("Access-Control-Allow-Origin") == (origin if allowed else None)


def test_python_source_reload_discards_outdated_plot_sessions(monkeypatch):
    sessions = {"previous-session": object()}
    monkeypatch.setattr(playground, "SESSIONS", sessions)
    monkeypatch.setattr(playground, "FILTER_VERSION", "stale-source-version")

    version = playground._reload_filter_if_changed()

    assert version == playground._filter_version()
    assert sessions == {}


def test_colormap_data_changes_invalidate_playground_version(tmp_path, monkeypatch):
    source = tmp_path / "cmaps.json"
    source.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(playground, "CMAP_SOURCE", source)
    original = playground._filter_version()

    source.write_text('{"new": []}', encoding="utf-8")

    assert playground._filter_version() != original


def test_playground_evicts_old_sessions_after_repeated_plot_refreshes(monkeypatch):
    sessions = {}
    monkeypatch.setattr(playground, "SESSIONS", sessions)
    query = {
        "mode": ["1d"],
        "resample": ["1"],
        "seed": ["3"],
        "cmap": ["iceshine"],
    }

    responses = [playground._create_plot(query) for _ in range(playground.SESSION_LIMIT + 1)]

    assert len(sessions) == playground.SESSION_LIMIT
    assert responses[0]["session_id"] not in sessions
    assert responses[-1]["session_id"] in sessions
