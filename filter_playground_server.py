"""Local Python API for the standalone filter playground."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import threading
import traceback
import uuid
from copy import deepcopy
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from numbers import Real
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib"))

filters_module = importlib.import_module("peregrin.src.filtering.filters")
FILTER_SOURCE = ROOT / "lib" / "peregrin" / "src" / "filtering" / "filters.py"
CMAP_SOURCE = FILTER_SOURCE.with_name("_cmaps.json")
FILTER_VERSION = ""
LOCK = threading.RLock()


@dataclass
class PlaygroundSession:
    selector: Any
    tracks: pl.DataFrame
    applied_tracks: pl.DataFrame
    applied_selection: dict[str, Any]
    x: str
    y: str | None
    data_seed: int
    revision: int = -1


SESSIONS: dict[str, PlaygroundSession] = {}
TRACK_COUNT = 12_000
SESSION_LIMIT = 4
PAGE_SIZE = 50
METRICS = ("speed_sd", "speed_mean", "track_displacement")


def _known_error(message: str) -> dict[str, Any]:
    filters_module.report(message, class_=ValueError)
    return {"error": message, "handled": True}


def _close_session(session: PlaygroundSession) -> None:
    widget = getattr(session.selector, "_widget", None)
    if widget is not None:
        widget.close()


def _filter_version() -> str:
    return hashlib.sha256(FILTER_SOURCE.read_bytes() + CMAP_SOURCE.read_bytes()).hexdigest()[:16]


def _reload_filter_if_changed() -> str:
    global FILTER_VERSION, filters_module
    with LOCK:
        version = _filter_version()
        if version != FILTER_VERSION:
            filters_module = importlib.reload(filters_module)
            FILTER_VERSION = version
            for session in SESSIONS.values():
                if isinstance(session, PlaygroundSession):
                    _close_session(session)
            SESSIONS.clear()
        return FILTER_VERSION


def _make_tracks(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cluster = np.arange(TRACK_COUNT) % 3
    speed_mean = np.abs(np.choose(cluster, [0.5, 1.5, 3.0]) + rng.normal(0, 0.35, TRACK_COUNT))
    speed_sd = np.abs(speed_mean * rng.uniform(0.08, 0.35, TRACK_COUNT) + rng.normal(0, 0.12, TRACK_COUNT))
    displacement = np.abs(speed_mean * rng.uniform(0.5, 2.0, TRACK_COUNT) + rng.normal(0, 0.25, TRACK_COUNT))
    speed_mean[::157] = 0
    speed_sd[::173] = 0
    displacement[::199] = 0
    return pl.DataFrame(
        {
            "track_uid": np.arange(1, TRACK_COUNT + 1, dtype=np.int64),
            "speed_sd": speed_sd,
            "speed_mean": speed_mean,
            "track_displacement": displacement,
        }
    )


def _page(session: PlaygroundSession, page: int = 0) -> dict[str, Any]:
    total = session.applied_tracks.height
    page = max(0, min(page, max(0, (total - 1) // PAGE_SIZE)))
    return {
        "columns": session.applied_tracks.columns,
        "rows": session.applied_tracks.slice(page * PAGE_SIZE, PAGE_SIZE).rows(),
        "page": page,
        "page_size": PAGE_SIZE,
        "total": total,
    }


def _valid_selection(selection: Any, is_2d: bool) -> bool:
    if not isinstance(selection, dict):
        return False
    if not selection:
        return True
    if not is_2d and set(selection) == {"range"}:
        bounds = selection["range"]
        return (
            isinstance(bounds, (list, tuple))
            and len(bounds) == 2
            and all(isinstance(value, Real) and np.isfinite(value) for value in bounds)
        )
    if is_2d and set(selection) == {"vertices"}:
        vertices = selection["vertices"]
        return (
            isinstance(vertices, (list, tuple))
            and len(vertices) >= 3
            and all(
                isinstance(vertex, (list, tuple))
                and len(vertex) == 2
                and all(isinstance(value, Real) and np.isfinite(value) for value in vertex)
                for vertex in vertices
            )
            and len({tuple(vertex) for vertex in vertices}) >= 3
        )
    return False


def _compatible_selection(selection: dict[str, Any], log: bool | str, is_2d: bool) -> bool:
    log_x = log is True or log == "x"
    log_y = is_2d and (log is True or log == "y")
    if "range" in selection:
        return not log_x or all(value > 0 for value in selection["range"])
    if "vertices" in selection:
        return all(
            (not log_x or x > 0) and (not log_y or y > 0)
            for x, y in selection["vertices"]
        )
    return True


def _plot_options(query: dict[str, list[str]]) -> dict[str, Any]:
    def get(name: str, default: str = "") -> str:
        return query.get(name, [default])[0]

    notices = []

    def fallback(message: str) -> None:
        filters_module.report(message, class_=ValueError)
        notices.append(message)

    def number(name: str, convert: Any, default: Any) -> Any:
        value = get(name)
        if not value:
            if name in query and name not in {"bins", "width", "height"}:
                fallback(f"Invalid {name!r}. Using {default!r}.")
            return default
        try:
            return convert(value)
        except (TypeError, ValueError):
            fallback(f"Invalid {name!r}. Using {default!r}.")
            return default

    mode = get("mode", "2d")
    if mode not in {"1d", "2d"}:
        return _known_error("mode must be '1d' or '2d'.")
    x = get("x", "speed_sd" if mode == "2d" else "speed_mean")
    y = get("y", "track_displacement") if mode == "2d" else None
    if x not in METRICS or (y is not None and y not in METRICS):
        return _known_error("Select available track metrics for the axes.")

    log_option = get("log", "false")
    if log_option not in {"false", "true", "x", "y"} or (mode == "1d" and log_option == "y"):
        fallback("Choose a supported log scale for the selected plot. Using False.")
        log_option = "false"
    log = {"false": False, "true": True, "x": "x", "y": "y"}[log_option]
    auto_apply, grid = get("auto_apply", "true"), get("grid", "true")
    if auto_apply not in {"true", "false"}:
        fallback("auto_apply must be true or false. Using True.")
        auto_apply = "true"
    if grid not in {"true", "false"}:
        fallback("grid must be true or false. Using True.")
        grid = "true"

    resample = number("resample", int, None)
    seed = number("seed", int, 41)
    data_seed = number("data_seed", int, seed)
    debounce_ms = number("debounce_ms", int, 160)
    bins = number("bins", int, None)
    point_size = number("point_size", float, 2.4)
    alpha = number("alpha", float, 0.8)
    bandwidth = number("bw", float, 1)
    grid_width = number("grid_width", float, 1)
    width = number("width", float, None)
    height = number("height", float, None)
    if data_seed < 0:
        fallback("data_seed must be non-negative. Using 41.")
        data_seed = 41
    if debounce_ms < 0:
        fallback("debounce_ms must be non-negative. Using 160.")
        debounce_ms = 160
    if (width is None) != (height is None):
        fallback("Set both figure dimensions. Using the default figure size.")
        width, height = None, None
    cmap = get("cmap", "rainbow")
    marker = get("marker", "o")
    background, grid_color = get("background", "#f0f0f0"), get("grid_color", "#f9f9f9")

    display_kw: dict[str, Any] = {
        "resample_n": resample,
        "seed": seed,
        "log": log,
        "show": False,
        "cmap": cmap,
        "hist_kw": {"bins": bins} if bins is not None else {},
        "scatter_kw": {"size": point_size, "alpha": alpha, "marker": marker, "bw": bandwidth},
        "background": background,
        "grid": grid == "true",
        "grid_color": grid_color,
        "grid_width": grid_width,
    }
    if width is not None and height is not None:
        display_kw["figsize"] = (width, height)
    return {
        "x": x,
        "y": y,
        "auto_apply": auto_apply == "true",
        "debounce_ms": debounce_ms,
        "data_seed": data_seed,
        "log": log,
        "display_kw": display_kw,
        "message": " ".join(notices),
    }


def _create_plot(
    query: dict[str, list[str]],
    previous_id: str | None = None,
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    options = _plot_options(query)
    if "error" in options:
        return options

    with LOCK:
        previous = SESSIONS.get(previous_id) if previous_id else None
        if previous_id and previous is None:
            return _known_error("The previous plot session expired; reload the playground.")
        x, y = options["x"], options["y"]
        tracks = (
            previous.tracks
            if previous is not None and previous.data_seed == options["data_seed"]
            else _make_tracks(options["data_seed"])
        )
        current: dict[str, Any] = {}
        applied: dict[str, Any] = {}
        message = options["message"]
        if previous is not None and (previous.x, previous.y) == (x, y):
            current = deepcopy(selection if selection is not None else previous.selector.selection)
            applied = deepcopy(previous.applied_selection)
            if not _valid_selection(current, y is not None):
                return _known_error("The previous selection is invalid.")
            gate_message = ""
            if not _compatible_selection(current, options["log"], y is not None):
                current, applied = {}, {}
                gate_message = "Selection cleared because it is incompatible with the logarithmic axes."
            elif not _compatible_selection(applied, options["log"], y is not None):
                applied = {}
                gate_message = "The last applied gate was cleared because it is incompatible with the logarithmic axes."
            if gate_message:
                filters_module.report(gate_message, class_="DataWarning")
                message = f"{message} {gate_message}".strip()
            if not current:
                applied = {}
        elif previous is not None and (previous.selector.selection or selection):
            message = f"{message} Selection cleared because the plotted metrics changed.".strip()

        selector = filters_module.filter(
            tracks, x, y,
            auto_apply=options["auto_apply"],
            debounce_ms=options["debounce_ms"],
        )
        if not selector.is_valid:
            return _known_error("The playground data cannot produce a valid filter.")
        selector.display(**options["display_kw"])
        widget = selector._widget
        if widget is None:
            return _known_error("The filter widget could not be created.")

        if options["auto_apply"]:
            if current:
                widget.set_state({"selection": current})
            selected = selector.apply(tracks)
            applied = selector.selection
        else:
            if applied:
                widget.set_state({"selection": applied})
                selected = selector.apply(tracks)
            else:
                selected = tracks
            if current != applied:
                widget.set_state({"selection": current})

        if selected is None:
            widget.close()
            return _known_error("The selection could not be applied to the playground data.")
        session = PlaygroundSession(selector, tracks, selected, deepcopy(applied), x, y, options["data_seed"])
        session_id = uuid.uuid4().hex
        if len(SESSIONS) >= SESSION_LIMIT:
            _close_session(SESSIONS.pop(next(iter(SESSIONS))))
        SESSIONS[session_id] = session
        return {
            "session_id": session_id,
            "plot": widget.plot,
            "selection": selector.selection,
            "pending": selector._dirty,
            "selected_count": selected.height,
            "table": _page(session),
            "message": message,
        }


class PlaygroundHandler(BaseHTTPRequestHandler):
    server_version = "PeregrinFilterPlayground/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[filter-playground] {self.address_string()} {fmt % args}")

    def _send_cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                local_origin = (
                    parsed.scheme in {"http", "https"}
                    and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                    and parsed.username is None
                    and parsed.password is None
                    and not parsed.path
                    and not parsed.query
                    and not parsed.fragment
                )
            except ValueError:
                local_origin = False
            if local_origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, exc: Exception) -> None:
        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        print(formatted, file=sys.stderr, end="")
        frames = traceback.extract_tb(exc.__traceback__)
        if isinstance(exc, SyntaxError) and exc.filename and exc.lineno:
            origin = {"file": exc.filename, "line": exc.lineno}
        elif frames:
            origin = {"file": frames[-1].filename, "line": frames[-1].lineno}
        else:
            origin = None
        self._send_json(status, {
            "error": f"{type(exc).__name__}: {exc}",
            "origin": origin,
            "traceback": formatted,
        })

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path)
        try:
            version = _reload_filter_if_changed()
            if path.path == "/api/version":
                self._send_json(200, {"version": version})
                return
            if path.path == "/api/colormaps":
                self._send_json(200, {"colormaps": filters_module.available_colormaps()})
                return
            if path.path == "/api/plot":
                result = _create_plot(parse_qs(path.query))
                self._send_json(400 if "error" in result else 200, result)
                return
            if path.path == "/api/tracks":
                query = parse_qs(path.query)
                session_id = query.get("session_id", [""])[0]
                try:
                    page = int(query.get("page", ["0"])[0])
                except ValueError:
                    self._send_json(400, _known_error("Page must be an integer."))
                    return
                with LOCK:
                    session = SESSIONS.get(session_id)
                    if session is None:
                        self._send_json(409, _known_error("Plot session expired; refresh the plot."))
                        return
                    result = _page(session, page)
                self._send_json(200, result)
                return
            self._send_json(404, {"error": "Unknown API endpoint."})
        except (TypeError, ValueError) as exc:
            self._send_error(400, exc)
        except Exception as exc:
            self._send_error(500, exc)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in {"/api/plot", "/api/selection", "/api/apply"}:
            self._send_json(404, {"error": "Unknown API endpoint."})
            return
        try:
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, _known_error("Invalid request body size."))
                return
            if size < 1 or size > 256_000:
                self._send_json(400, _known_error("Request body must be between 1 and 256000 bytes."))
                return
            try:
                body = json.loads(self.rfile.read(size))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, _known_error("Request body must be valid JSON."))
                return
            if not isinstance(body, dict):
                self._send_json(400, _known_error("Request body must be a JSON object."))
                return

            _reload_filter_if_changed()
            if path == "/api/plot":
                options = body.get("options", {})
                previous_id = body.get("previous_id")
                selection = body.get("selection")
                if (
                    not isinstance(options, dict)
                    or any(not isinstance(key, str) or not isinstance(value, (str, int, float, bool)) for key, value in options.items())
                    or (previous_id is not None and not isinstance(previous_id, str))
                    or (selection is not None and not isinstance(selection, dict))
                ):
                    self._send_json(400, _known_error("Invalid plot options or previous selection."))
                    return
                query = {
                    key: [str(value).lower() if isinstance(value, bool) else str(value)]
                    for key, value in options.items()
                }
                result = _create_plot(query, previous_id=previous_id, selection=selection)
                self._send_json(400 if "error" in result else 200, result)
                return

            session_id = body.get("session_id")
            if not isinstance(session_id, str):
                self._send_json(400, _known_error("A session_id is required."))
                return
            with LOCK:
                session = SESSIONS.get(session_id)
                if session is None:
                    self._send_json(409, _known_error("Plot session expired; refresh the plot."))
                    return
                selector = session.selector
                if path == "/api/selection":
                    selection = body.get("selection")
                    revision = body.get("revision")
                    if revision is not None and not isinstance(revision, int):
                        self._send_json(400, _known_error("Selection revision must be an integer."))
                        return
                    if not _valid_selection(selection, session.y is not None):
                        self._send_json(400, _known_error("A valid selection object is required."))
                        return
                    scale = True if selector._log_x and selector._log_y else (
                        "x" if selector._log_x else "y" if selector._log_y else False
                    )
                    if not _compatible_selection(selection, scale, session.y is not None):
                        self._send_json(400, _known_error("Selection coordinates must be positive on logarithmic axes."))
                        return
                    if revision is None or revision >= session.revision:
                        if revision is not None:
                            session.revision = revision
                        selector._widget.set_state({"selection": selection})
                        if selector.auto_apply or not selection:
                            selected = selector.apply(session.tracks)
                            if selected is None:
                                self._send_json(400, _known_error("The selection could not be applied."))
                                return
                            session.applied_tracks = selected
                            session.applied_selection = selector.selection
                else:
                    selected = selector.apply(session.tracks)
                    if selected is None:
                        self._send_json(400, _known_error("The selection could not be applied."))
                        return
                    session.applied_tracks = selected
                    session.applied_selection = selector.selection
                result = {
                    "selected_count": session.applied_tracks.height,
                    "pending": selector._dirty,
                    "table": _page(session),
                }
            self._send_json(200, result)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_error(400, exc)
        except Exception as exc:
            self._send_error(500, exc)


def main() -> None:
    _reload_filter_if_changed()
    server = ThreadingHTTPServer(("127.0.0.1", 8765), PlaygroundHandler)
    print("Python filter playground API listening at http://127.0.0.1:8765")
    print(f"Watching Python filter source: {FILTER_SOURCE}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping filter playground API.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
