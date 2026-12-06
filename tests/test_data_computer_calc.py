from pathlib import Path
import sys
import subprocess
import numpy as np
import polars as pl
import pytest

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import compute_spots, compute_tracks, compute_timepoints, compute_timelags
from peregrin.data import load_exemplary
from peregrin.src.data_compute import Calc


@pytest.fixture(scope="module")
def example_data():
    return load_exemplary("b_cells")


@pytest.fixture(scope="module")
def spots(example_data):
    return compute_spots(example_data)


@pytest.fixture(scope="module")
def enriched_spots(example_data):
    return compute_spots(example_data, enriched=True)


@pytest.fixture(scope="module")
def representative_spots(enriched_spots):
    category_columns = ["set", "subset", "group"]
    selected_tracks = (
        enriched_spots.select(category_columns + ["track_uid"])
        .unique(maintain_order=True)
        .group_by(category_columns, maintain_order=True)
        .head(2)
        .select("track_uid")
        .unique()
    )
    return (
        enriched_spots.join(selected_tracks, on="track_uid", how="inner")
        .filter(pl.col("frame") < 8)
    )


@pytest.fixture
def calculator(spots):
    calc = Calc()
    calc.DEFAULT_CATEGORIES = [
        column for column in calc.DEFAULT_CATEGORIES if column in spots.columns
    ]
    return calc


def test_compute_spots_assigns_dense_frames_and_step_metrics(example_data, spots):
    assert spots.height == example_data.height
    assert {
        "track_id",
        "track_uid",
        "frame",
        "time_point",
        "x_coordinate",
        "y_coordinate",
        "distance",
        "direction",
    }.issubset(spots.columns)

    per_track = spots.group_by("track_uid").agg(
        pl.col("frame").min().alias("first_frame"),
        pl.col("frame").n_unique().alias("unique_frames"),
        pl.col("time_point").n_unique().alias("unique_times"),
    )
    assert (per_track["first_frame"] == 0).all()
    assert (per_track["unique_frames"] == per_track["unique_times"]).all()

    first_steps = spots.filter(pl.col("frame") == 0)
    assert first_steps["track_uid"].n_unique() == per_track.height
    assert first_steps["distance"].null_count() == per_track.height
    assert first_steps["direction"].null_count() == per_track.height
    assert spots.filter(pl.col("frame") > 0)["distance"].drop_nulls().len() > 0


def test_compute_spots_enriched_adds_cumulative_metrics(spots, enriched_spots):
    assert enriched_spots.height == spots.height
    assert {
        "cum_track_length",
        "cum_track_displacement",
        "cum_directionality",
        "cum_speed_mean",
        "cum_mean_straight_line_speed",
        "cum_forward_progression_linearity",
        "cum_sum_directional_change",
        "cum_mean_directional_change",
    }.issubset(enriched_spots.columns)
    assert "cum_track_length" not in spots.columns

    final_lengths = enriched_spots.group_by("track_uid").agg(
        pl.col("cum_track_length").last().alias("length")
    )["length"].drop_nulls()
    assert final_lengths.len() == enriched_spots["track_uid"].n_unique()
    assert (final_lengths >= 0).all()


def test_compute_tracks_returns_documented_metrics_and_consistent_aggregates(spots, enriched_spots, representative_spots):
    tracks = compute_tracks(enriched_spots)
    expected_metrics = {
        "track_id",
        "track_uid",
        "x_location",
        "y_location",
        "track_length",
        "track_displacement",
        "directionality",
        "speed_min",
        "speed_max",
        "speed_mean",
        "speed_sd",
        "speed_median",
        "mean_straight_line_speed",
        "forward_progression_linearity",
        "greatest_distance",
        "straightness",
        "track_start_frame",
        "track_end_frame",
        "track_points",
        "direction_mean",
        "direction_var",
        "mean_directional_change",
        "mean_directional_change_rate",
    }
    assert expected_metrics.issubset(tracks.columns)
    assert tracks.height == spots["track_uid"].n_unique()
    assert tracks["track_uid"].n_unique() == tracks.height

    spot_lengths = spots.group_by("track_uid").agg(
        pl.col("distance").sum().alias("spot_track_length")
    )
    length_comparison = tracks.join(spot_lengths, on="track_uid")
    max_length_error = length_comparison.select(
        (pl.col("track_length") - pl.col("spot_track_length")).abs().max()
    ).item()
    assert max_length_error == pytest.approx(0)

    max_directionality_error = tracks.select(
        (
            pl.col("directionality")
            - pl.col("track_displacement") / pl.col("track_length")
        )
        .abs()
        .max()
    ).item()
    assert max_directionality_error == pytest.approx(0, abs=1e-10)
    assert tracks.select(
        (
            pl.col("track_end_frame") - pl.col("track_start_frame") + 1
            == pl.col("track_points")
        ).all()
    ).item()

    speeds = compute_tracks(representative_spots, subset="speed")
    assert {
        "speed_min",
        "speed_max",
        "speed_mean",
        "speed_sd",
        "speed_median",
    }.issubset(speeds.columns)
    assert "track_length" not in speeds.columns

    directionality = compute_tracks(representative_spots, subset=["directionality"])
    assert {"track_length", "track_displacement", "directionality"}.issubset(
        directionality.columns
    )

    straightness = compute_tracks(representative_spots, subset=["straightness"])
    assert {"track_length", "greatest_distance", "straightness"}.issubset(
        straightness.columns
    )


def test_compute_timepoints_supports_metric_subsets_and_grouping_levels(representative_spots):
    timepoints = compute_timepoints(
        representative_spots,
        subset=["cum_track_length", "instantaneous_speed", "tracks_contributing"],
        grouping_level="highest",
    )
    assert {
        "grouping_level",
        "set",
        "time_point",
        "frame",
        "tracks_contributing",
    }.issubset(timepoints.columns)
    assert {
        f"cum_track_length_{stat}"
        for stat in ("min", "max", "mean", "median", "sd")
    }.issubset(timepoints.columns)
    assert {
        f"instantaneous_speed_{stat}"
        for stat in ("min", "max", "mean", "median", "sd")
    }.issubset(timepoints.columns)
    assert "cum_track_displacement_mean" not in timepoints.columns
    assert set(timepoints["grouping_level"].cast(pl.String).unique().to_list()) == {
        "set"
    }
    assert (timepoints["tracks_contributing"] > 0).all()

    multiple_levels = compute_timepoints(
        representative_spots,
        subset=["tracks_contributing"],
        grouping_level=[0, 1],
    )
    assert set(
        multiple_levels["grouping_level"].cast(pl.String).unique().to_list()
    ) == {"group", "subset"}


@pytest.mark.parametrize(
    ("grouping_level", "expected_level", "expected_categories"),
    [
        ("highest", "set", {"set"}),
        ("lowest", "subset", {"subset", "set"}),
        (0, "group", {"group", "subset", "set"}),
        (1, "subset", {"subset", "set"}),
        (2, "set", {"set"}),
        ("group", "group", {"group", "subset", "set"}),
        ("subset", "subset", {"subset", "set"}),
        ("set", "set", {"set"}),
    ],
)
def test_compute_timepoints_supports_grouping_level_names_and_indices(
    representative_spots, grouping_level, expected_level, expected_categories
):
    result = compute_timepoints(
        representative_spots,
        subset=["tracks_contributing"],
        grouping_level=grouping_level,
    )

    assert set(result["grouping_level"].cast(pl.String).unique().to_list()) == {
        expected_level
    }
    assert expected_categories.issubset(result.columns)
    assert result.height > 0
    assert (result["tracks_contributing"] > 0).all()


def test_compute_timepoints_supports_multiple_grouping_levels(representative_spots):
    result = compute_timepoints(
        representative_spots,
        subset=["tracks_contributing"],
        grouping_level=[0, 2],
    )

    assert set(result["grouping_level"].cast(pl.String).unique().to_list()) == {
        "group",
        "set",
    }
    assert {"group", "subset", "set"}.issubset(result.columns)


def test_compute_timelags_reports_msd_pair_counts_and_turning_statistics(representative_spots):
    timelags = compute_timelags(
        representative_spots,
        subset=[
            "MSD",
            "tracks_contributing",
            "position_pairs_contributing",
            "directional_change",
        ],
        grouping_level="highest",
    )
    assert {
        "grouping_level",
        "set",
        "frame_lag",
        "time_lag",
        "MSD",
        "MSD_min",
        "MSD_max",
        "MSD_sd",
        "tracks_contributing",
        "position_pairs_contributing",
        "directional_change_mean",
        "directional_change_var",
    }.issubset(timelags.columns)
    assert (timelags["frame_lag"] > 0).all()
    assert (timelags["time_lag"] > 0).all()
    assert (timelags["position_pairs_contributing"] > 0).all()

    assert timelags.select(
        (
            (pl.col("MSD_min") <= pl.col("MSD"))
            & (pl.col("MSD") <= pl.col("MSD_max"))
        ).all()
    ).item()
    variances = timelags["directional_change_var"].drop_nulls().to_numpy()
    assert np.all(np.isfinite(variances))
    assert np.all((variances >= 0) & (variances <= 1))

    lag_steps = timelags.select(
        (pl.col("time_lag") / pl.col("frame_lag")).unique()
    ).to_series()
    assert lag_steps.len() == 1


@pytest.mark.parametrize(
    ("grouping_level", "expected_level", "expected_categories"),
    [
        ("highest", "set", {"set"}),
        ("lowest", "subset", {"subset", "set"}),
        (0, "group", {"group", "subset", "set"}),
        (1, "subset", {"subset", "set"}),
        (2, "set", {"set"}),
        ("group", "group", {"group", "subset", "set"}),
        ("subset", "subset", {"subset", "set"}),
        ("set", "set", {"set"}),
    ],
)
def test_compute_timelags_supports_grouping_level_names_and_indices(
    representative_spots, grouping_level, expected_level, expected_categories
):
    result = compute_timelags(
        representative_spots,
        subset=["position_pairs_contributing"],
        grouping_level=grouping_level,
    )

    assert set(result["grouping_level"].cast(pl.String).unique().to_list()) == {
        expected_level
    }
    assert expected_categories.issubset(result.columns)
    assert result.height > 0
    assert (result["position_pairs_contributing"] > 0).all()


def test_compute_timelags_supports_multiple_grouping_levels(representative_spots):
    result = compute_timelags(
        representative_spots,
        subset=["position_pairs_contributing"],
        grouping_level=[0, 2],
    )

    assert set(result["grouping_level"].cast(pl.String).unique().to_list()) == {
        "group",
        "set",
    }
    assert {"group", "subset", "set"}.issubset(result.columns)


def test_calc_statistical_defaults_and_per_call_alias_overrides(calculator, representative_spots):
    configured = Calc(
        inferential_error=True,
        bootstrap_ci=False,
        ci_confidence=0.75,
        ci_statistic="median",
        bootstrap_resamples=80,
        bootstrap_ci_method="percentile",
    )
    configured.DEFAULT_CATEGORIES = calculator.DEFAULT_CATEGORIES

    defaults = configured._stats_configuration()
    assert defaults.inferential_error is True
    assert defaults.bootstrap_ci is False
    assert defaults.ci_confidence == pytest.approx(0.75)
    assert defaults.ci_statistic is np.median
    assert defaults.bootstrap_resamples == 80
    assert defaults.bootstrap_ci_method == "percentile"

    default_result = configured.timepoints(
        representative_spots,
        subset=["cum_track_length"],
        grouping_level="highest",
    )
    assert "cum_track_length_sem" in default_result.columns
    assert not any("_ci" in column for column in default_result.columns)

    overridden = configured.timepoints(
        representative_spots,
        subset=["cum_track_length"],
        grouping_level="highest",
        sem=False,
        ci=True,
        confidence=90,
        ci_resamples=64,
        ci_method="basic",
        ci_stat="mean",
    )
    assert "cum_track_length_sem" not in overridden.columns
    assert "cum_track_length_mean_ci90_low" in overridden.columns
    assert "cum_track_length_mean_ci90_high" in overridden.columns
    assert configured._ci_method_used == "basic"

    low = overridden["cum_track_length_mean_ci90_low"].drop_nulls().to_numpy()
    high = overridden["cum_track_length_mean_ci90_high"].drop_nulls().to_numpy()
    finite_bounds = np.isfinite(low) & np.isfinite(high)
    assert finite_bounds.any()
    assert np.all(low[finite_bounds] <= high[finite_bounds])

    unchanged_defaults = configured._stats_configuration()
    assert unchanged_defaults.inferential_error is True
    assert unchanged_defaults.bootstrap_ci is False
    assert unchanged_defaults.ci_confidence == pytest.approx(0.75)
    assert unchanged_defaults.ci_statistic is np.median
    assert unchanged_defaults.bootstrap_resamples == 80
    assert unchanged_defaults.bootstrap_ci_method == "percentile"


def test_calc_timelags_applies_sem_and_bootstrap_options(calculator, representative_spots):
    result = calculator.timelags(
        representative_spots,
        subset=["MSD"],
        grouping_level="highest",
        sem=True,
        ci=True,
        confidence=0.8,
        ci_resamples=64,
        ci_method="percentile",
    )
    assert "MSD_sem" in result.columns
    assert "MSD_ci80_low" in result.columns
    assert "MSD_ci80_high" in result.columns
    assert calculator._ci_method_used == "percentile"

    low = result["MSD_ci80_low"].drop_nulls().to_numpy()
    high = result["MSD_ci80_high"].drop_nulls().to_numpy()
    finite_bounds = np.isfinite(low) & np.isfinite(high)
    assert finite_bounds.any()
    assert np.all(low[finite_bounds] <= high[finite_bounds])


@pytest.mark.parametrize("method", ["percentile", "basic", "BCa"])
def test_calc_ci_supports_documented_bootstrap_methods(calculator, method):
    values = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
    bounds = calculator.ci(
        values,
        ci_confidence=0.9,
        bootstrap_resamples=256,
        bootstrap_ci_method=method,
        seed=17,
    )
    repeated_bounds = calculator.ci(
        values,
        ci_confidence=0.9,
        bootstrap_resamples=256,
        bootstrap_ci_method=method,
        seed=17,
    )
    assert calculator._ci_method_used == method
    assert np.isfinite(bounds).all()
    assert bounds[0] <= bounds[1]
    assert bounds == repeated_bounds


if __name__ == "__main__":
    # This registers a missing platformdirs pytest plugin.
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:platformdirs",
        str(Path(__file__).resolve()),
        "-q",
        "-rxX",
    ]
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1])
    raise SystemExit(result.returncode)