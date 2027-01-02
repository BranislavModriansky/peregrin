from pathlib import Path
import json
import sys

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

from peregrin import filter
from peregrin.src.computing import calculator


def test_plot_ranges_use_finite_values_and_recognized_metric_names(capsys):
    tracks = pl.DataFrame({
        "track_uid": [1, 2, 3, 4, 5],
        "speed_sd": [0.2, float("nan"), float("inf"), 0.8, 1.2],
        "speed_mean": [1.0, 0.3, 1.0, 4.0, float("-inf")],
    })
    selector = filter(tracks, "speed_sd", "speed_mean")
    chart = selector._plot()

    assert chart["x"] == [0.2, 0.8]
    assert chart["y"] == [1.0, 4.0]
    assert chart["x_extent"] == pytest.approx([0.17, 0.83])
    assert chart["y_extent"] == pytest.approx([0.85, 4.15])
    json.dumps(chart, allow_nan=False)
    assert "Failed to recognize <metric>" not in capsys.readouterr().out


def test_observed_range_does_not_report_known_metrics_as_unrecognized(capsys):
    observed = calculator.get_range(np.array([1.0, 3.0]), "speed_sd", true_range=False)
    assert observed == (1.0, 3.0)
    assert "Failed to recognize <metric>" not in capsys.readouterr().out

    calculator.get_range(np.array([1.0, 3.0]), "not_a_metric", true_range=True)
    assert "Failed to recognize <metric>" in capsys.readouterr().out


def test_range_extensions_receive_the_data_and_preserve_metric_ranges():
    values = np.array([2.0, 10.0])
    assert calculator.get_range(values, "speed_sd", true_range=False) == (2, 10)
    assert calculator.get_range(values, "speed_sd", true_range=False, extend=lambda a: (max(a) - min(a)) / 4) == (0, 12)
    assert calculator.get_range(values, "speed_sd", true_range=False, extend=(lambda a: 1, lambda a: 3)) == (1, 13)
    assert calculator.get_range(values, "speed_sd", extend=lambda a: 1) == (-1, 11)
    assert calculator.get_range(np.array([0.2, 0.8]), "cum_straightness", extend=lambda a: 0.1) == pytest.approx((-0.1, 1.1))
    assert calculator.get_range(np.array([0.2, 0.8]), "direction") == pytest.approx((0, 2 * np.pi))
    log_values = np.log(values)
    assert calculator.get_range(log_values, "speed_sd", true_range=False, extend=lambda a: (max(a) - min(a)) * 0.05) == pytest.approx(
        (log_values[0] - np.ptp(log_values) * 0.05, log_values[1] + np.ptp(log_values) * 0.05)
    )


def test_filter_log_padding_is_five_percent_in_log_space():
    tracks = pl.DataFrame({"track_uid": [1, 2], "speed_mean": [1.0, 100.0]})
    lo, hi = filter(tracks, "speed_mean")._plot(log="x")["x_extent"]
    assert lo == pytest.approx(np.exp(-0.05 * np.log(100)))
    assert hi == pytest.approx(np.exp(1.05 * np.log(100)))


@pytest.mark.parametrize("scale", [False, True])
def test_no_plottable_values_produce_a_valid_empty_chart_with_warning(scale, capsys):
    tracks = pl.DataFrame({
        "track_uid": [1, 2],
        "speed_mean": [float("nan"), float("inf")],
    })
    chart = filter(tracks, "speed_mean")._plot(log=scale)

    assert chart["x"] == []
    assert chart["valid"] == 0
    assert chart["x_extent"] == ([1.0, 10.0] if scale else [0.0, 1.0])
    assert chart["notice"]
    assert "plot" in capsys.readouterr().out.lower()
    json.dumps(chart, allow_nan=False)


@pytest.mark.parametrize("value,scale", [(0.0, False), (2.0, False), (2.0, True)])
def test_constant_data_has_finite_non_degenerate_axes(value, scale):
    tracks = pl.DataFrame({"track_uid": [1, 2], "speed_mean": [value, value]})
    chart = filter(tracks, "speed_mean")._plot(log=scale)

    lo, hi = chart["x_extent"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
    assert lo <= value <= hi
    if scale:
        assert lo > 0
    json.dumps(chart, allow_nan=False)


def test_display_can_create_widget_without_displaying_it(monkeypatch):
    pytest.importorskip("anywidget")
    import IPython.display

    displayed = []
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    tracks = pl.DataFrame({"track_uid": [1, 2], "speed_mean": [1.0, 2.0]})
    selector = filter(tracks, "speed_mean")

    assert selector.display(show=False) is selector
    assert displayed == []
    json.dumps(selector._widget.plot, allow_nan=False)
    selector._widget.close()


def test_nonfinite_debounce_logs_and_uses_a_json_safe_default(capsys):
    tracks = pl.DataFrame({"track_uid": [1, 2], "speed_mean": [1.0, 2.0]})
    chart = filter(tracks, "speed_mean", debounce_ms=float("nan"))._plot()
    assert chart["debounce_ms"] == 250
    assert "debounce_ms" in chart["notice"]
    assert "ValueError" in capsys.readouterr().out
    json.dumps(chart, allow_nan=False)


@pytest.fixture
def tracks():
    return pl.DataFrame({
        "track_uid": [1, 2, 3, 4, 5],
        "speed_mean": [1.0, 10.0, 100.0, 0.0, float("nan")],
        "track_displacement": [1.0, 20.0, 100.0, 4.0, 5.0],
    })


def test_log_scales_exclude_invalid_values_and_report_warning(tracks, capsys):
    selector = filter(tracks, "speed_mean", "track_displacement")
    linear = selector._plot()
    assert not linear["log_x"] and not linear["log_y"]
    assert linear["valid"] == 4

    chart = selector._plot(log=True)
    assert chart["log_x"] and chart["log_y"]
    assert chart["x"] == [1, 10, 100]
    assert chart["y"] == [1, 20, 100]
    assert chart["valid"] == 3
    assert chart["x_extent"][0] > 0
    assert "Excluded 2" in chart["notice"]
    assert "Excluded 2" in capsys.readouterr().out


def test_log_gating_follows_the_polygon_as_drawn_in_log_space(tracks):
    selector = filter(tracks, "speed_mean", "track_displacement")
    selector.set_selection({"vertices": [[1, 1], [100, 1], [100, 100], [1, 10]]})
    assert 2 not in selector.ids.to_list()

    selector._plot(log=True)
    assert 2 in selector.ids.to_list()
    assert 4 not in selector.ids.to_list()
    assert selector.selection["vertices"][1] == [100.0, 1.0]

    selector._plot(log=False)
    assert 2 not in selector.ids.to_list()


def test_log_range_filters_all_positive_tracks_not_only_the_sample(tracks):
    selector = filter(tracks, "speed_mean")
    chart = selector._plot(log="x", resample_n=1)
    assert len(chart["x"]) == 1
    selector.set_selection({"range": [1, 100]})
    assert selector.ids.to_list() == [1, 2, 3]
    assert selector.apply(tracks)["track_uid"].to_list() == [1, 2, 3]


def test_scale_change_marks_manual_selection_pending(tracks):
    selector = filter(tracks, "speed_mean", "track_displacement", auto_apply=False)
    selector.set_selection({"vertices": [[1, 1], [100, 1], [100, 100], [1, 10]]})
    selector.apply(tracks)
    selector._plot(log=True)
    assert selector._dirty
    assert 2 in selector.apply(tracks)["track_uid"].to_list()


@pytest.mark.parametrize(
    "mode,x_log,y_log,expected",
    [("x", True, False, [1, 10, 100]), ("y", False, True, [1, 10, 100, 0])],
)
def test_individual_log_axes(tracks, mode, x_log, y_log, expected):
    chart = filter(tracks, "speed_mean", "track_displacement")._plot(log=mode)
    assert chart["log_x"] is x_log
    assert chart["log_y"] is y_log
    assert chart["x"] == expected


def test_log_y_keeps_negative_x_values_in_the_polygon_gate():
    df = pl.DataFrame({
        "track_uid": [1, 2, 3],
        "speed_mean": [-5.0, 5.0, 5.0],
        "track_displacement": [10.0, 10.0, 0.0],
    })
    selector = filter(df, "speed_mean", "track_displacement")
    selector._plot(log="y")
    selector.set_selection({"vertices": [[-10, 1], [10, 1], [10, 100], [-10, 100]]})
    assert selector.ids.to_list() == [1, 2]


def test_histogram_log_only_applies_to_x_and_empty_log_data_is_safe(capsys):
    selector = filter(pl.DataFrame({"track_uid": [1, 2], "speed_mean": [0.0, -1.0]}), "speed_mean")
    chart = selector._plot(log=True)
    assert chart["log_x"] is True and chart["log_y"] is False
    assert chart["x"] == [] and chart["x_extent"] == [1.0, 10.0]
    assert "Excluded 2" in chart["notice"]
    assert "Excluded 2" in capsys.readouterr().out
    fallback = selector._plot(log="y")
    assert not fallback["log_x"] and not fallback["log_y"]
    assert "count axis" in fallback["notice"]


def test_log_clears_or_rejects_nonpositive_gates_with_a_logged_message(tracks, capsys):
    selector = filter(tracks, "speed_mean")
    selector.set_selection({"range": [-1, 10]})
    chart = selector._plot(log=True)
    assert selector.selection == {}
    assert "cleared" in chart["notice"].lower()
    selector.set_selection({"range": [-1, 10]})
    assert selector.selection == {}
    assert "positive selection" in capsys.readouterr().out


def test_log_uses_default_for_invalid_modes_and_handles_extreme_finite_values():
    df = pl.DataFrame({"track_uid": [1, 2], "speed_mean": [np.nextafter(0.0, 1.0), np.finfo(float).max]})
    selector = filter(df, "speed_mean")
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        plot = selector._plot(log=True)
    assert 0 < plot["x_extent"][0] < plot["x_extent"][1] <= np.finfo(float).max
    for mode in ("bad", 1, None):
        chart = selector._plot(log=mode)
        assert chart["log_x"] is False
        assert "log" in chart["notice"]


def test_display_passes_all_requested_style_options(tracks, monkeypatch):
    pytest.importorskip("anywidget")
    import IPython.display

    displayed = []
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    selector = filter(tracks, "speed_mean", "track_displacement").display(
        log="x",
        hist_kw={"bins": 12},
        scatter_kw={"size": 6, "alpha": 0.35, "marker": "s"},
        background="#123456",
        grid=False,
        grid_color="red",
        grid_width=2.5,
    )
    plot = displayed[0].plot
    assert plot["log_x"] and not plot["log_y"]
    assert plot["hist_bins"] == 12
    assert plot["point_size"] == 6 and plot["scatter_alpha"] == 0.35
    assert plot["scatter_marker"] == "s"
    assert plot["background"] == "#123456"
    assert plot["grid"] is False and plot["grid_color"] == "#ff0000"
    assert plot["grid_width"] == 2.5
    displayed[0].set_state({
        "selection": {"vertices": [[1, 1], [100, 1], [100, 100], [1, 10]]}
    })
    assert 2 in selector.ids.to_list()
    assert displayed[0].selected_count == len(selector.ids)
    selector._widget.close()


def test_scatter_bandwidth_multiplier_reaches_widget(tracks):
    pytest.importorskip("anywidget")
    selector = filter(tracks, "speed_mean", "track_displacement")
    selector.display(show=False, scatter_kw={"bw": 1.7, "alpha": 0.4})
    assert selector._widget.plot["bw_factor"] == 1.7
    assert selector._widget.plot["scatter_alpha"] == 0.4
    selector._widget.close()


@pytest.mark.parametrize("bw", [0, -1, float("nan"), float("inf"), "bad"])
def test_invalid_bandwidth_is_logged_and_defaults_to_one(tracks, bw, capsys):
    selector = filter(tracks, "speed_mean", "track_displacement")
    selector._resolve_kw({"scatter_kw": {"bw": bw, "alpha": 0.4}})
    plot = selector._plot()
    assert plot["bw_factor"] == 1
    assert plot["scatter_alpha"] == 0.4
    assert "bw" in plot["notice"]
    assert "ValueError" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs,field,expected",
    [
        ({"hist_kw": {"bins": 0}}, "hist_bins", None),
        ({"hist_kw": {"bins": 2.5}}, "hist_bins", None),
        ({"hist_kw": {"unknown": 2}}, "hist_bins", None),
        ({"scatter_kw": {"size": float("nan")}}, "point_size", 2.4),
        ({"scatter_kw": {"alpha": 1.5}}, "scatter_alpha", 0.8),
        ({"scatter_kw": {"marker": "invalid"}}, "scatter_marker", "o"),
        ({"grid": "yes"}, "grid", True),
        ({"grid_width": -1}, "grid_width", 1.0),
        ({"background": "not-a-color"}, "background", "#f0f0f0"),
        ({"grid_color": None}, "grid_color", "#f9f9f9"),
        ({"cmap": "not-a-colormap"}, "cmap", "rainbow"),
        ({"figsize": (-1, float("nan"))}, "size", [6.0, 3.0]),
    ],
)
def test_invalid_style_options_log_and_use_a_notified_default(tracks, kwargs, field, expected, capsys):
    selector = filter(tracks, "speed_mean")
    selector._resolve_kw(kwargs)
    chart = selector._plot()

    assert chart[field] == expected
    assert "using" in chart["notice"].lower()
    assert "ValueError" in capsys.readouterr().out
    json.dumps(chart, allow_nan=False)


def test_invalid_resampling_and_log_options_log_and_use_defaults(tracks, capsys):
    selector = filter(tracks, "speed_mean")
    chart = selector._plot(resample_n=-4, seed=-1, log="invalid")

    assert chart["seed"] == 42
    assert chart["log_x"] is False
    assert len(chart["x"]) == 4
    assert "resample_n" in chart["notice"] and "seed" in chart["notice"]
    assert "log" in chart["notice"]
    assert "ValueError" in capsys.readouterr().out
