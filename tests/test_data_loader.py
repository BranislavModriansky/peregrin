from pathlib import Path
import sys

import polars as pl

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import load_data, make_tree
from peregrin.data import load_exemplary, exemplary_metadata
from peregrin.src.data_handling.input.data_loader import DataLoader
from peregrin.src.data_handling.input.metadata_manager import (
    FileMetadata,
    Input,
    InputMetadata,
)


data = load_exemplary('b_cells')


def test_loader_attaches_file_metadata_and_updates_it_on_unit_conversion(monkeypatch):
    source = pl.DataFrame(
        {
            "TRACK_ID": [1, 1],
            "POSITION_T": [0.0, 1.0],
            "POSITION_X": [1.0, 2.0],
            "POSITION_Y": [3.0, 4.0],
        }
    )
    second_source = pl.DataFrame(
        {
            "TRACK_ID": [1, 1],
            "POSITION_T": [0.0, 1000.0],
            "POSITION_X": [2.0, 3.0],
            "POSITION_Y": [5.0, 6.0],
        }
    )
    sources = {"first.csv": source, "second.csv": second_source}
    metadata_by_file = {
        "first.csv": {
            "spatialunits": "μm",
            "timeunits": "s",
            "timeinterval": 1.0,
            "nframes": 2,
            "columns": source.columns,
        },
        "second.csv": {
            "spatialunits": "nm",
            "timeunits": "ms",
            "timeinterval": 1000.0,
            "nframes": 2,
            "columns": second_source.columns,
        }
    }
    loader = DataLoader()

    def read_file(filepath):
        return sources[filepath], {filepath: metadata_by_file[filepath]}

    monkeypatch.setattr(loader, "_read_file", read_file)

    loaded = loader.load_data(
        ["first.csv", "second.csv"],
        colnames={
            "id": "TRACK_ID",
            "t": "POSITION_T",
            "x": "POSITION_X",
            "y": "POSITION_Y",
        },
        convert_spatial_to="nm",
        convert_time_to="ms",
    )

    assert isinstance(loaded, Input)
    assert isinstance(loaded.metadata, InputMetadata)
    assert set(loaded.metadata.file_metadata) == {"first.csv", "second.csv"}
    for file_metadata in loaded.metadata.file_metadata.values():
        assert isinstance(file_metadata, FileMetadata)
        assert file_metadata.spatialunits == "nm"
        assert file_metadata.timeunits == "ms"
        assert file_metadata.timeinterval == 1000.0
        assert file_metadata.nframes == 2
    assert loaded.metadata.spatialunits == "nm"
    assert loaded.metadata.timeunits == "ms"
    assert loaded.metadata.timeinterval == 1000.0
    assert loaded.metadata.file_metadata["first.csv"].columns == set(source.columns)
    assert loaded.metadata.file_metadata["second.csv"].columns == set(
        second_source.columns
    )
    assert loaded.df["x_coordinate"].to_list() == [1000.0, 2000.0, 2.0, 3.0]
    assert loaded.df["y_coordinate"].to_list() == [3000.0, 4000.0, 5.0, 6.0]
    assert loaded.df["time_point"].to_list() == [0.0, 1000.0, 0.0, 1000.0]

