from pathlib import Path
import sys

import numpy as np
import polars as pl
import pytest

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import Calculator, PeregrinDF
from peregrin.src.data_handling.input.metadata_manager import PeregrinInputDF, InputMetadata


@pytest.fixture
def trajectories():
    return pl.DataFrame(
        {
            "set": ["sample"] * 6,
            "group": ["horizontal"] * 3 + ["vertical"] * 3,
            "track_id": [1, 1, 1, 2, 2, 2],
            "time_point": [0.0, 1.0, 2.0] * 2,
            "x_coordinate": [0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
            "y_coordinate": [0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
        }
    )


@pytest.fixture
def input_with_metadata(trajectories):
    metadata = InputMetadata(
        timeinterval=2.0,
        nframes=3,
        timeunits="s",
        spatialunits="μm",
        columns=set(trajectories.columns),
    )
    return PeregrinInputDF(trajectories, metadata)


def test_spots_reads_input_metadata_and_computes_per_step_metrics(
    input_with_metadata,
):
    calc = Calculator()

    spots = calc.spots(input_with_metadata, enriched=True)

    assert isinstance(spots, pl.DataFrame)
    assert spots.height == 6
    expected_spot_columns = {
        "set",
        "group",
        "track_id",
        "track_uid",
        "frame",
        "time_point",
        "x_coordinate",
        "y_coordinate",
        "distance",
        "direction",
        "cum_track_length",
        "cum_track_displacement",
        "cum_greatest_distance",
        "cum_straightness",
        "cum_directionality",
        "cum_speed_mean",
        "cum_mean_straight_line_speed",
        "cum_forward_progression_linearity",
        "directional_change",
        "cum_sum_directional_change",
        "cum_mean_directional_change",
        "cum_mean_directional_change_rate",
        "cum_direction_mean",
        "cum_direction_var",
        "instantaneous_speed",
    }
    assert expected_spot_columns.issubset(spots.columns)
    assert calc.timeinterval == pytest.approx(2.0)
    assert calc.nframes == 3
    assert calc.timeunits == "s"
    assert calc.spatialunits == "μm"

    first_steps = spots.filter(pl.col("frame") == 0)
    assert first_steps.height == 2
    assert first_steps["distance"].null_count() == 2
    assert spots.filter(pl.col("frame") > 0)["distance"].to_list() == [1.0] * 4
    assert spots.filter(pl.col("frame") > 0)["instantaneous_speed"].to_list() == [
        0.5
    ] * 4


def test_track_uid_and_track_metrics_are_computed_by_calculator(trajectories):
    calc = Calculator()
    assigned = calc.assign_track_uid(trajectories)
    spots = calc.spots(trajectories)

    assert assigned["track_uid"].n_unique() == 2
    all_tracks = calc.tracks(spots)
    expected_track_columns = {
        "set",
        "group",
        "track_id",
        "track_uid",
        "y_location",
        "x_location",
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
    assert expected_track_columns.issubset(all_tracks.columns)

    tracks = calc.tracks(spots, subset="directionality")

    assert tracks.height == 2
    assert {
        "set",
        "group",
        "track_id",
        "track_uid",
        "track_length",
        "track_displacement",
        "directionality",
    }.issubset(tracks.columns)
    assert "speed_mean" not in tracks.columns
    assert tracks["track_length"].to_list() == [2.0, 2.0]
    assert tracks["track_displacement"].to_list() == [2.0, 2.0]
    assert tracks["directionality"].to_list() == [1.0, 1.0]


def test_timepoint_and_timelag_wrappers_apply_metadata_and_subsets(
    input_with_metadata,
):
    calc = Calculator()
    spots = calc.spots(input_with_metadata, enriched=True)

    all_timepoints = calc.timepoints(spots, grouping_lvl="set")
    linear_timepoint_metrics = (
        "cum_track_length",
        "cum_track_displacement",
        "cum_greatest_distance",
        "cum_straightness",
        "cum_directionality",
        "instantaneous_speed",
        "cum_speed_mean",
        "cum_mean_straight_line_speed",
        "cum_forward_progression_linearity",
        "cum_sum_directional_change",
        "cum_mean_directional_change",
    )
    descriptive_statistics = ("min", "max", "mean", "median", "sd")
    expected_timepoint_columns = {
        "set",
        "grouping_lvl",
        "time_point",
        "frame",
        "tracks_contributing",
        *(
            f"{metric}_{statistic}"
            for metric in linear_timepoint_metrics
            for statistic in descriptive_statistics
        ),
        "cum_direction_mean_mean",
        "cum_direction_mean_var",
        "instantaneous_direction_mean",
        "instantaneous_direction_var",
    }
    assert expected_timepoint_columns.issubset(all_timepoints.columns)

    timepoints = calc.timepoints(
        spots,
        subset=["instantaneous_speed", "tracks_contributing"],
        grouping_lvl="set",
    )
    assert {
        "set",
        "grouping_lvl",
        "time_point",
        "frame",
        "instantaneous_speed_min",
        "instantaneous_speed_max",
        "instantaneous_speed_mean",
        "instantaneous_speed_median",
        "instantaneous_speed_sd",
        "tracks_contributing",
    }.issubset(timepoints.columns)
    at_second_frame = timepoints.filter(pl.col("frame") == 1)
    assert at_second_frame.height == 1
    assert at_second_frame["instantaneous_speed_mean"].item() == pytest.approx(0.5)
    assert at_second_frame["tracks_contributing"].item() == 2

    timelags = calc.timelags(
        spots,
        subset=["MSD", "tracks_contributing", "position_pairs_contributing"],
        grouping_lvl="set",
    )
    assert {
        "set",
        "grouping_lvl",
        "frame_lag",
        "time_lag",
        "MSD",
        "MSD_min",
        "MSD_max",
        "MSD_sd",
        "tracks_contributing",
        "position_pairs_contributing",
    }.issubset(timelags.columns)
    first_lag = timelags.filter(pl.col("frame_lag") == 1)
    assert first_lag.height == 1
    assert first_lag["time_lag"].item() == pytest.approx(2.0)
    assert first_lag["MSD"].item() == pytest.approx(1.0)
    assert first_lag["tracks_contributing"].item() == 2
    assert first_lag["position_pairs_contributing"].item() == 4

    all_timelags = calc.timelags(spots, grouping_lvl="set")
    assert {
        "set",
        "grouping_lvl",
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
    }.issubset(all_timelags.columns)


def test_timelags_averages_track_msds_equally_before_category_grouping():
    data = pl.DataFrame(
        {
            "set": ["sample"] * 6,
            "group": ["replicate"] * 6,
            "track_id": [1, 1, 1, 1, 2, 2],
            "time_point": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0],
            "x_coordinate": [0.0, 1.0, 2.0, 3.0, 0.0, 2.0],
            "y_coordinate": [0.0] * 6,
        }
    )
    calc = Calculator(inferential_error=True)
    spots = calc.spots(data)

    grouped = calc.timelags(
        spots,
        subset=["MSD", "tracks_contributing", "position_pairs_contributing"],
        grouping_lvl="set",
    ).filter(pl.col("frame_lag") == 1)
    per_track = calc.timelags(
        spots,
        subset=["MSD", "tracks_contributing", "position_pairs_contributing"],
        grouping_lvl="track_uid",
    ).filter(pl.col("frame_lag") == 1)

    assert grouped["MSD"].item() == pytest.approx(2.5)
    assert grouped["MSD_sem"].item() == pytest.approx(1.5)
    assert grouped["tracks_contributing"].item() == 2
    assert grouped["position_pairs_contributing"].item() == 4
    assert sorted(per_track["MSD"].to_list()) == [1.0, 4.0]


def test_equate_computes_requested_track_metrics_from_raw_data(trajectories):
    tracks = Calculator().equate(
        trajectories,
        to="tracks",
        subset="track_length",
    )

    assert tracks.height == 2
    assert tracks["track_length"].to_list() == [2.0, 2.0]


def test_timepoint_and_timelag_outputs_include_error_columns(input_with_metadata):
    calc = Calculator(
        inferential_error=True,
        bootstrap_ci=True,
        ci_confidence=0.8,
        bootstrap_resamples=32,
        bootstrap_ci_method="percentile",
    )
    spots = calc.spots(input_with_metadata, enriched=True)

    timepoints = calc.timepoints(
        spots,
        subset="cum_track_length",
        grouping_lvl="set",
    )
    assert {
        "set",
        "grouping_lvl",
        "time_point",
        "frame",
        "cum_track_length_min",
        "cum_track_length_max",
        "cum_track_length_mean",
        "cum_track_length_median",
        "cum_track_length_sd",
        "cum_track_length_sem",
        "cum_track_length_mean_ci80_low",
        "cum_track_length_mean_ci80_high",
    }.issubset(timepoints.columns)

    timelags = calc.timelags(
        spots,
        subset="MSD",
        grouping_lvl="set",
    )
    assert {
        "set",
        "grouping_lvl",
        "frame_lag",
        "time_lag",
        "MSD",
        "MSD_min",
        "MSD_max",
        "MSD_sd",
        "MSD_sem",
        "MSD_ci80_low",
        "MSD_ci80_high",
    }.issubset(timelags.columns)


def test_metadata_properties_and_unit_helpers_preserve_values():
    calc = Calculator()

    assert calc.default_categories == (
        "track_uid",
        "subsubgroup",
        "subgroup",
        "group",
        "subset",
        "set",
    )
    assert calc.get_units("x_coordinate", "instantaneous_speed", "unknown") == {
        "x_coordinate": "<unresolved>",
        "instantaneous_speed": "<unresolved> ⋅ <unresolved>⁻¹",
        "unknown": "<unknown>",
    }
    assert calc.convert_units(1.0, "μm", "nm") == pytest.approx(1000.0)
    assert calc.get_unit_conversion_factor("s", "ms") == pytest.approx(1000.0)
    assert isinstance(calc, Calculator)


def test_statistical_wrappers_and_settings():
    calc = Calculator(
        inferential_error=True,
        bootstrap_ci=False,
        ci_confidence=0.8,
        ci_statistic="median",
        bootstrap_resamples=64,
        bootstrap_ci_method="percentile",
    )

    assert calc.inferential_error is True
    assert calc.bootstrap_ci is False
    assert calc.get_ci_confidence() == pytest.approx(80.0)
    assert calc.get_ci_confidence(fmt="fraction") == pytest.approx(0.8)
    assert calc.get_ci_statistic() == "median"
    assert calc.get_ci_statistic(fmt="callable") is np.median
    assert calc.sem([1.0, 2.0, 3.0]) == pytest.approx(1.0 / np.sqrt(3.0))
    np.testing.assert_allclose(calc.wrap_pi(np.array([3.0 * np.pi])), [-np.pi])

    values = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    bounds = calc.ci(values, seed=17)
    repeated_bounds = calc.ci(values, seed=17)
    assert np.isfinite(bounds).all()
    assert bounds[0] <= bounds[1]
    assert bounds == repeated_bounds

    calc.inferential_error = False
    calc.bootstrap_ci = True
    calc.ci_confidence = 0.9
    calc.ci_statistic = "max"
    calc.bootstrap_resamples = 32
    calc.bootstrap_ci_method = "basic"
    assert calc.inferential_error is False
    assert calc.bootstrap_ci is True
    assert calc.ci_confidence == pytest.approx(0.9)
    assert calc.ci_statistic is np.max
    assert calc.bootstrap_resamples == 32
    assert calc.bootstrap_ci_method == "basic"


cmd = "python -m pytest tests/test_data_computer_calc.py -q"