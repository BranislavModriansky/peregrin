from pathlib import Path
import gc
import json
import sys
import weakref

import numpy as np
import polars as pl
import pytest

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import Filter, filter
from peregrin.src.filtering.filters import available_colormaps
from peregrin.src.graph_assembly.painter import Dyes
from peregrin.src.messages.logging import Logger
from matplotlib.colors import to_rgb


def test_range_filter_updates_ids_and_applies_to_other_track_data():
    df = pl.DataFrame({
        "track_uid": [1, 2, 3, 4, 5],
        "speed": [0.0, 1.0, 2.0, None, float("nan")],
        "extra": ["a", "b", "c", "d", "e"],
    })
    selector = filter(df, "speed")
    assert selector.ids.to_list() == [1, 2, 3, 4, 5]
    assert selector.apply(df).equals(df)

    selector.set_selection({"range": [2, 1]})
    assert selector.selection == {"range": [1.0, 2.0]}
    assert selector.ids.to_list() == [2, 3]
    spots = pl.DataFrame({"track_uid": [3, 2, 3, 1], "frame": [0, 0, 1, 0]})
    assert selector.apply(spots)["track_uid"].to_list() == [3, 2, 3]
    selector.set_selection(None)
    assert selector.apply(df).equals(df)


def test_polygon_filter_includes_edges_and_excludes_invalid_metrics():
    df = pl.DataFrame({
        "track_uid": [1, 2, 3, 4, 5, 6],
        "x": [0.5, 0.0, 1.0, 1.5, None, float("inf")],
        "y": [0.5, 0.5, 1.0, 0.5, 0.5, 0.5],
    })
    selector = Filter(df, "x", "y")
    selector.set_selection({"vertices": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    assert selector.ids.to_list() == [1, 2, 3]
    assert selector.apply(df)["track_uid"].to_list() == [1, 2, 3]


def test_concave_polygon_does_not_select_its_cutout():
    df = pl.DataFrame({
        "track_uid": [1, 2, 3],
        "x": [0.5, 1.5, 1.0],
        "y": [1.5, 1.5, 1.0],
    })
    selector = filter(df, "x", "y")
    selector.set_selection({"vertices": [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]})
    assert selector.ids.to_list() == [1, 3]


def test_manual_selection_reports_and_returns_last_applied_ids(capsys):
    df = pl.DataFrame({"track_uid": [1, 2, 3], "x": [1, 2, 3]})
    selector = filter(df, "x", auto_apply=False)
    selector.set_selection({"range": [2, 3]})
    assert selector.ids.to_list() == [1, 2, 3]
    assert "call apply(df)" in capsys.readouterr().out
    assert selector.apply(df)["track_uid"].to_list() == [2, 3]
    assert selector.ids.to_list() == [2, 3]
    selector.set_selection(None)
    assert selector.ids.to_list() == [1, 2, 3]


def test_empty_selection_does_not_run_filtering(monkeypatch):
    df = pl.DataFrame({"track_uid": [1, 2], "x": [1, 2]})
    selector = filter(df, "x")

    def unexpected():
        pytest.fail("An empty selection should not be applied.")

    monkeypatch.setattr(selector, "_update_ids", unexpected)
    assert selector.ids.to_list() == [1, 2]
    selector.set_selection(None)
    assert selector.apply(df).equals(df)


@pytest.mark.parametrize(
    "selection",
    ["invalid", {"range": [1]}, {"range": [1, float("nan")]}, {"vertices": [[1, 2]]}],
)
def test_invalid_gate_is_logged_and_leaves_existing_gate_unchanged(selection, capsys):
    df = pl.DataFrame({"track_uid": [1, 2, 3], "x": [1, 2, 3]})
    selector = filter(df, "x")
    selector.set_selection({"range": [1, 2]})
    selector.set_selection(selection)
    assert selector.selection == {"range": [1.0, 2.0]}
    assert selector.ids.to_list() == [1, 2]
    assert "Error" in capsys.readouterr().out


def test_invalid_widget_gate_is_logged_and_restores_the_previous_gate(capsys):
    pytest.importorskip("anywidget")
    df = pl.DataFrame({"track_uid": [1, 2, 3], "x": [1, 2, 3]})
    selector = filter(df, "x", auto_apply=False).display(show=False)
    selector.set_selection({"range": [1, 2]})
    selector.apply(df)

    selector._widget.set_state({"selection": {"range": [float("nan"), 3]}})
    assert selector.selection == {"range": [1.0, 2.0]}
    assert selector._widget.selection == selector.selection
    assert not selector._dirty
    assert selector.ids.to_list() == [1, 2]
    assert "finite numbers" in capsys.readouterr().out
    selector._widget.close()


def test_apply_without_track_ids_logs_and_returns_none(capsys):
    df = pl.DataFrame({"track_uid": [1, 2], "x": [1, 2]})
    selector = filter(df, "x")
    selector.set_selection({"range": [1, 1]})
    assert selector.apply(pl.DataFrame({"x": [1, 2]})) is None
    assert "track_uid" in capsys.readouterr().out


def test_failed_manual_apply_keeps_the_selection_pending():
    df = pl.DataFrame({"track_uid": [1, 2], "x": [1, 2]})
    selector = filter(df, "x", auto_apply=False)
    selector.set_selection({"range": [1, 1]})

    assert selector.apply(pl.DataFrame({"x": [1, 2]})) is None
    assert selector._dirty
    assert selector.apply(df)["track_uid"].to_list() == [1]


def test_configured_logger_can_still_raise_on_invalid_filter_data(monkeypatch):
    monkeypatch.setattr(Logger, "mode", "raise")
    with pytest.raises(ValueError, match="track_uid"):
        filter(pl.DataFrame({"x": [1]}), "x")


def test_configured_logger_can_cache_invalid_filter_data(monkeypatch, tmp_path):
    log_file = tmp_path / "filter-log.json"
    monkeypatch.setattr(Logger, "mode", "cache")
    monkeypatch.setattr(Logger, "LOG_FILE", log_file)
    selector = filter(pl.DataFrame({"x": [1]}), "x")
    assert not selector.is_valid
    entries = json.loads(log_file.read_text(encoding="utf-8"))
    assert entries[0]["class"] == "ValueError"
    assert "track_uid" in entries[0]["message"]


def test_selector_does_not_retain_input_dataframe():
    df = pl.DataFrame({"track_uid": [1, 2], "x": [1, 2], "unused": ["a", "b"]})
    source = weakref.ref(df)
    selector = filter(df, "x")
    del df
    gc.collect()
    assert source() is None
    selector.set_selection({"range": [2, 2]})
    assert selector.ids.to_list() == [2]


def test_plot_data_returns_sampled_serializable_data_for_python_frontends():
    df = pl.DataFrame({
        "track_uid": range(100),
        "x": np.arange(100, dtype=float),
        "y": np.arange(100, dtype=float) ** 2,
    })
    selector = filter(df, "x", "y")
    selector._resolve_kw({"cmap": "magma"})
    payload = selector._plot(resample_n=12, seed=17)
    assert len(payload["x"]) == 12
    assert len(payload["y"]) == 12
    assert payload["total"] == 100
    assert isinstance(payload["x_label"], str)
    assert isinstance(payload["y_label"], str)
    assert len(selector.ids) == 100


def test_plot_size_and_continuous_colormaps_are_available_to_frontends():
    df = pl.DataFrame({"track_uid": [1], "x": [1.0]})
    selector = filter(df, "x")
    assert selector._plot()["size"] == [6.0, 3.0]
    selector._resolve_kw({"figsize": (7.5, 4)})
    assert selector._plot()["size"] == [7.5, 4.0]

    names = available_colormaps()
    assert {"viridis", "viridis_r", "iceshine", "cherry"} <= set(names)
    assert "Accent" not in names and "Accent_r" not in names
    for name in names:
        selector._resolve_kw({"cmap": name})
        palette = selector._plot()["palette"]
        assert palette
        assert all(len(color) == 3 and all(0 <= channel <= 1 for channel in color) for color in palette)
        if not name.endswith("_r"):
            selector._resolve_kw({"cmap": f"{name}_r"})
            assert selector._plot()["palette"] == palette[::-1]
    for name in ("iceshine", "cherry"):
        expected = [list(to_rgb(color)) for color in getattr(Dyes, name)]
        selector._resolve_kw({"cmap": name})
        assert selector._plot()["palette"] == expected
        selector._resolve_kw({"cmap": f"{name}_r"})
        assert selector._plot()["palette"] == expected[::-1]


def test_histogram_and_scatter_use_distinct_default_sample_sizes():
    df = pl.DataFrame({
        "track_uid": range(60000),
        "x": np.arange(60000, dtype=float),
        "y": np.arange(60000, dtype=float),
    })
    histogram = filter(df, "x")
    scatter = filter(df, "x", "y")
    assert len(histogram._plot()["x"]) == 50000
    assert len(histogram._plot(resample_n=0)["x"]) == 50000
    assert len(histogram._plot(resample_n=True)["x"]) == 1
    assert len(scatter._plot()["x"]) == 5000
    assert len(histogram._plot(resample_n=1234)["x"]) == 1234
    histogram.set_selection({"range": [0, 59999]})
    assert len(histogram.ids) == 60000


@pytest.mark.parametrize("size", [(0, 5), (5, -1), (float("nan"), 2), (3,), "6x6"])
def test_plot_size_logs_and_uses_default_for_invalid_dimensions(size, capsys):
    selector = filter(pl.DataFrame({"track_uid": [1], "x": [1.0]}), "x")
    selector._resolve_kw({"figsize": size})
    chart = selector._plot()
    assert chart["size"] == [6.0, 3.0]
    assert "figsize" in chart["notice"]
    assert "ValueError" in capsys.readouterr().out


def test_unknown_colormap_logs_and_uses_default(capsys):
    selector = filter(pl.DataFrame({"track_uid": [1], "x": [1.0]}), "x")
    for name in ("not_a_colormap", "not_a_colormap_r", "viridis_r_r", None):
        selector._resolve_kw({"cmap": name})
        chart = selector._plot()
        assert chart["cmap"] == "rainbow"
        assert "continuous" in chart["notice"]
    assert "ValueError" in capsys.readouterr().out


def test_mutating_plot_palette_does_not_change_cached_colormaps():
    selector = filter(pl.DataFrame({"track_uid": [1], "x": [1.0]}), "x")
    selector._resolve_kw({"cmap": "viridis"})
    palette = selector._plot()["palette"]
    original = palette[0][:]
    palette[0][0] = -1
    assert selector._plot()["palette"][0] == original
    selector._resolve_kw({"cmap": "viridis_r"})
    assert selector._plot()["palette"][-1] == original


@pytest.mark.parametrize(
    "df,x,y,message",
    [
        (pl.DataFrame({"x": [1]}), "x", None, "track_uid"),
        (pl.DataFrame({"track_uid": [1, 1], "x": [1, 2]}), "x", None, "unique"),
        (pl.DataFrame({"track_uid": [None], "x": [1]}), "x", None, "null"),
        (pl.DataFrame({"track_uid": [float("nan")], "x": [1]}), "x", None, "finite"),
        (pl.DataFrame({"track_uid": [1], "x": ["bad"]}), "x", None, "numeric"),
        (pl.DataFrame({"track_uid": [1], "x": [1]}), "x", "missing", "missing"),
    ],
)
def test_invalid_track_data_logs_and_disables_selector(df, x, y, message, capsys):
    selector = filter(df, x, y)
    assert not selector.is_valid
    assert selector.ids is None
    assert selector.apply(df) is None
    assert selector.display(show=False) is selector
    assert selector._widget is None
    assert message in capsys.readouterr().out


def test_widget_uses_a_sample_but_filters_the_full_data(monkeypatch):
    pytest.importorskip("anywidget")
    import IPython.display

    displayed = []
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    df = pl.DataFrame({"track_uid": range(10001), "x": np.arange(10001)})
    selector = filter(df, "x").display(resample_n=50, seed=7, figsize=(5, 4), cmap="cherry_r")
    widget = displayed[0]
    assert len(widget.plot["x"]) == 50
    assert widget.plot["size"] == [5.0, 4.0]
    assert widget.plot["palette"][0] == list(to_rgb(Dyes.cherry[-1]))
    assert widget.plot["x_extent"][0] <= 0
    assert widget.plot["x_extent"][1] > 10000

    widget.set_state({"selection": {"range": [0, 9999]}})
    assert len(selector.ids) == 10000
    assert widget.selected_count == 10000
    assert selector.apply(df).height == 10000
    selector.display()
    assert len(displayed[-1].plot["x"]) == 10001
    widget.close()
    displayed[-1].close()


def test_widget_logs_and_shows_empty_chart_for_unrepresentable_plot_extents(monkeypatch, capsys):
    pytest.importorskip("anywidget")
    import IPython.display

    displayed = []
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    df = pl.DataFrame({"track_uid": [1, 2], "x": [-1e308, 1e308]})
    selector = filter(df, "x").display()
    assert displayed[0].plot["x"] == []
    assert "range is too large" in displayed[0].plot["notice"]
    assert "range is too large" in capsys.readouterr().out
    displayed[0].close()
