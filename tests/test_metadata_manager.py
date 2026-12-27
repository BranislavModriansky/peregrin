from pathlib import Path
import sys

import polars as pl
import pytest
from polars.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

from peregrin import Calculator, PeregrinDF
from peregrin.src.data_handling.input.data_loader import DataLoader
from peregrin.src.data_handling.input.metadata_manager import InputMetadata, PeregrinInputDF
from peregrin.src.object_interface import DataObject


@pytest.fixture(params=["input", "computed"])
def frame(request):
    data = pl.DataFrame({"group": ["b", "a", "a"], "value": [3, 1, 2]})
    if request.param == "input":
        return PeregrinInputDF(
            data,
            InputMetadata(timeunits="s", spatialunits="um", timeinterval=2),
        )
    return PeregrinDF(data, timeunits="s", spatialunits="um", timeinterval=2)


def assert_preserved(source, result, expected):
    assert type(result) is type(source)
    assert isinstance(result, pl.DataFrame)
    assert_frame_equal(result, expected)
    assert (result.timeunits, result.spatialunits, result.timeinterval) == (
        source.timeunits,
        source.spatialunits,
        source.timeinterval,
    )
    if isinstance(source, PeregrinInputDF):
        assert result.metadata is source.metadata


def test_dataframe_methods_and_indexing_preserve_metadata(frame):
    raw = pl.DataFrame({"group": ["b", "a", "a"], "value": [3, 1, 2]})
    result = (
        frame.with_columns(doubled=pl.col("value") * 2)
        .sort("value", descending=True)
        .filter(pl.col("value") > 1)
        .drop("group", "value")
        .clone()
    )
    expected = (
        raw.with_columns(doubled=pl.col("value") * 2)
        .sort("value", descending=True)
        .filter(pl.col("value") > 1)
        .drop("group", "value")
        .clone()
    )
    assert_preserved(frame, result, expected)
    assert_preserved(frame, frame[:2], raw[:2])
    assert_preserved(frame, frame[["value"]], raw[["value"]])
    assert isinstance(frame["value"], pl.Series)
    assert frame["value"].to_list() == [3, 1, 2]
    assert frame.df is frame
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        frame.drop("missing")


def test_grouping_partitioning_and_lazy_queries_preserve_metadata(frame):
    raw = pl.DataFrame({"group": ["b", "a", "a"], "value": [3, 1, 2]})
    assert_preserved(
        frame,
        frame.group_by("group").agg(pl.col("value").sum()).sort("group"),
        raw.group_by("group").agg(pl.col("value").sum()).sort("group"),
    )
    for (key, part), (raw_key, raw_part) in zip(
        frame.group_by("group", maintain_order=True),
        raw.group_by("group", maintain_order=True),
    ):
        assert key == raw_key
        assert_preserved(frame, part, raw_part)

    parts = frame.partition_by("group", as_dict=True, maintain_order=True)
    expected = raw.partition_by("group", as_dict=True, maintain_order=True)
    assert parts.keys() == expected.keys()
    for key in parts:
        assert_preserved(frame, parts[key], expected[key])

    lazy = frame.lazy().filter(pl.col("value") > 1)
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.timeinterval == frame.timeinterval
    assert_preserved(frame, lazy.collect(), raw.lazy().filter(pl.col("value") > 1).collect())
    assert_preserved(
        frame,
        lazy.group_by("group").agg(pl.col("value").sum()).collect().sort("group"),
        raw.lazy().filter(pl.col("value") > 1).group_by("group").agg(pl.col("value").sum()).collect().sort("group"),
    )


def test_inplace_operations_and_callbacks_follow_polars(frame):
    raw = pl.DataFrame({"group": ["b", "a", "a"], "value": [3, 1, 2]})
    assert frame.drop_in_place("group").to_list() == raw.drop_in_place("group").to_list()
    assert_preserved(frame, frame, raw)
    result = frame.pipe(lambda data: data.with_columns(extra=pl.col("value") + 1))
    assert_preserved(frame, result, raw.with_columns(extra=pl.col("value") + 1))
    assert_preserved(frame, frame.pipe(pl.DataFrame), raw)


def test_operators_iterators_and_mutating_methods_follow_polars(frame):
    numeric = frame.select("value")
    raw = pl.DataFrame({"value": [3, 1, 2]})
    for result, expected in (
        (numeric + 1, raw + 1),
        (2 * numeric, 2 * raw),
        (numeric > 1, raw > 1),
    ):
        assert_preserved(frame, result, expected)

    slices = list(numeric.iter_slices(2))
    for actual, expected in zip(slices, raw.iter_slices(2)):
        assert_preserved(frame, actual, expected)

    result = numeric.vstack(numeric, in_place=True)
    expected = raw.vstack(raw, in_place=True)
    assert result is numeric
    assert_preserved(frame, numeric, expected)


def test_custom_subclass_attributes_and_explicit_metadata_are_preserved(frame):
    class CustomFrame(PeregrinDF):
        __slots__ = ("label",)

    custom = CustomFrame(frame)
    custom.label = "sample"
    result = custom.sort("value")
    assert isinstance(result, CustomFrame)
    assert result.label == "sample"
    assert result.timeinterval == frame.timeinterval

    override = PeregrinDF(frame, timeinterval=4)
    assert override.timeinterval == 4
    with pytest.raises(AttributeError):
        override.timeinterval = 5


def test_transformed_input_flows_through_calculator():
    raw = pl.DataFrame({
        "track_id": [1, 1, 1],
        "time_point": [0.0, 1.0, 2.0],
        "x_coordinate": [0.0, 1.0, 2.0],
        "y_coordinate": [0.0, 0.0, 0.0],
    })
    metadata = InputMetadata(timeunits="s", spatialunits="um", timeinterval=2, nframes=3)
    source = PeregrinInputDF(raw, metadata)
    transformed = (
        source.with_columns(odd=pl.col("time_point") % 2 == 1)
        .filter(pl.col("odd"))
        .drop("odd")
        .sort("time_point")
    )
    calc = Calculator()
    spots = calc.spots(transformed)
    assert isinstance(spots, PeregrinDF)
    assert spots.height == 1
    assert (spots.timeunits, spots.spatialunits, spots.timeinterval) == ("s", source.spatialunits, 2)
    assert calc.nframes == 3
    lazy_spots = Calculator().spots(transformed.lazy())
    assert lazy_spots.timeinterval == 2
    assert lazy_spots.height == 1
    plain_calculator = Calculator()
    plain_calculator.spots(raw)
    assert plain_calculator.timeinterval == 1


def test_loader_to_data_object_preserves_metadata(monkeypatch):
    loader = DataLoader()
    raw = pl.DataFrame({
        "TRACK_ID": [1, 1, 1],
        "POSITION_T": [0.0, 2.0, 4.0],
        "POSITION_X": [0.0, 1.0, 2.0],
        "POSITION_Y": [0.0, 0.0, 0.0],
    })
    monkeypatch.setattr(
        loader,
        "_read_file",
        lambda path: (raw, {path: {
            "timeunits": "s", "spatialunits": "um",
            "timeinterval": 2, "nframes": 3, "columns": raw.columns,
        }}),
    )
    loaded = loader.load_data("tracks.csv")
    transformed = loaded.filter(pl.col("time_point") > 0).sort("time_point")
    spots = DataObject()(transformed).spots_data()
    assert isinstance(spots, PeregrinDF)
    assert (spots.timeunits, spots.spatialunits, spots.timeinterval) == (
        loaded.timeunits, loaded.spatialunits, loaded.timeinterval,
    )
    assert spots.height == 2
    calc = Calculator()
    outputs = (
        calc.tracks(spots, subset="track_length"),
        calc.timepoints(spots, subset="instantaneous_speed", grouping_lvl="set"),
        calc.timelags(spots, subset="MSD", grouping_lvl="set"),
    )
    for output in outputs:
        assert isinstance(output, PeregrinDF)
        assert output.height > 0
        assert (output.timeunits, output.spatialunits, output.timeinterval) == (
            spots.timeunits, spots.spatialunits, spots.timeinterval,
        )
        assert output.clone().timeinterval == spots.timeinterval