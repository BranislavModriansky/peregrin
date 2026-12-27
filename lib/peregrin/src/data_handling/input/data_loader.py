from __future__ import annotations
import re

import xml.etree.ElementTree as ET
import polars as pl
import numpy as np
import os.path as op
from typing import Dict, List, Optional, Tuple
from os import PathLike
from concurrent.futures import ThreadPoolExecutor

from ...messages import log
from ...utils import get_alias, map_aliases
from ...computing import calculator as calc
from ...computing.metrics.unit_converter import SPATIALUNITS_ALIASES, TIMEUNITS_ALIASES
import io


from .metadata_manager import PeregrinInputDF, InputMetadata
from .directory_reader import make_tree, FileTree, ensure_cached, is_remote



class DataLoader:

    # Define the category hierarchy and their corresponding levels
    CATEGORIES = {
        'set': 5,
        'subset': 4,
        'group': 3,
        'subgroup': 2,
        'subsubgroup': 1
    }

    KEYWORD_ALIASES = {
        'spatialunits': (
            'spatialunit', 
            'spatial_units', 
            'spatial_unit'
        ),
        'timeunits': (
            'timeunit', 
            'time_units', 
            'time_unit'
        ),
        'convert_spatialunits': (
            'convert_spatial_units_to',
            'convert_spatial_units',
            'convert_spatial_unit',
            'convert_spatial_to',
            'convert_spatial'
        ),
        'convert_timeunits': (
            'convert_time_units_to',
            'convert_time_units',
            'convert_time_unit',
            'convert_time_to',
            'convert_time'
        ),
    }

    def load_data(
        self, 
        from_: PathLike[str] | list | dict = None,
        colnames: dict = {
            'id': 'TRACK_ID', 
            't': 'POSITION_T', 
            'x': 'POSITION_X', 
            'y': 'POSITION_Y'
        }, 
        keep_columns: Optional[list[str] | bool] = None,
        **kwargs
    ) -> pl.DataFrame:
        
        """
        Load tracking data from any number of files into a single DataFrame, 
        while assigning condition and replicate labels. This method is used
        to prepare data for further handling in the computations, using the 
        `peregrin` library.
        
        Parameters
        ----------
        from_ : PathLike[str] | list[PathLike[str]] | dict | FileTree
            Either a list of file paths or a dictionary with keys as category indicies and values either as dicts (subcategories) or lists of file paths.
            A single file path/URL, a local directory, a remote directory URL (e.g. a GitHub folder) or a `FileTree` returned by `make_tree()` are accepted as well.
            Data can be categorized up to 5 levels deep having the following structure:

        ```
        { set: { subset: { group: { subgroup: { subsubgroup: file }}}}}

        Input example 1 (3-level categorization using lists of file paths):
        [ [ ['path/to/file01.csv', 'path/to/file02.csv'], 
            ['path/to/file03.csv', 'path/to/file04.csv'] ], 
          [ ['path/to/file05.csv', 'path/to/file06.csv'], 
            ['path/to/file07.csv', 'path/to/file08.csv'] ] ]

        Input example 2 (3-level categorization using dictionaries):
        {   'condition1': {
                'bio_replicate1': [ 
                    'path/to/tech_replicate_A-10-10-10.csv', 
                    'path/to/tech_replicate_B-10-10-10.csv' ], 
                'bio_replicate2': [
                    'path/to/tech_replicate_A-11-10-10.csv', 
                    'path/to/tech_replicate_B-11-10-10.csv' ] },
            'condition2': {
                'bio_replicate1': [
                    'path/to/tech_replicate_A-18-10-10.csv', 
                    'path/to/tech_replicate_B-18-10-10.csv' ],
                'bio_replicate2': [
                    'path/to/tech_replicate_A-20-10-10.csv', 
                    'path/to/tech_replicate_B-20-10-10.csv' ] }     }

        Input example 3 (4-level categorization using dictionaries):
        {'A': {'A1': {'A1a': {'A1an': ['path/to/file01.csv', 'path/to/file02.csv'],
                              'A1am': ['path/to/file03.csv', 'path/to/file04.csv']},
                      'A1b': {'A1bn': ['path/to/file05.csv', 'path/to/file06.csv'],
                              'A1bm': ['path/to/file07.csv', 'path/to/file08.csv']}},
               'A2': {'A2a': {'A2an': ['path/to/file09.csv', 'path/to/file10.csv'],
                              'A2am': ['path/to/file11.csv', 'path/to/file12.csv']},
                      'A2b': {'A2bn': ['path/to/file13.csv', 'path/to/file14.csv'],
                              'A2bm': ['path/to/file15.csv', 'path/to/file16.csv']}}},
         'B': {'B1': {'B1a': {'B1an': ['path/to/file17.csv', 'path/to/file18.csv'],
                              'B1am': ['path/to/file19.csv', 'path/to/file20.csv']},
                      'B1b': {'B1bn': ['path/to/file21.csv', 'path/to/file22.csv'],
                              'B1bm': ['path/to/file23.csv', 'path/to/file24.csv']}},
               'B2': {'B2a': {'B2an': ['path/to/file25.csv', 'path/to/file26.csv'],
                              'B2am': ['path/to/file27.csv', 'path/to/file28.csv']},
                      'B2b': {'B2bn': ['path/to/file29.csv', 'path/to/file30.csv'],
                              'B2bm': ['path/to/file31.csv', 'path/to/file32.csv']}}}}
        
        ```
         See more detailed documentation of this method here: https://branislavmodriansky.github.io/peregrin/lib/overview.html

        colnames : dict
            A dictionary specifying the column names for track identifiers, time points, and x/y coordinates. 
            With the default {'id': None, 't': None, 'x': None, 'y': None}, the method will NOT attempt to 
            automatically detect these columns.
        
        keep : list[str] | bool, default None
            A list of column names from the original input data to be retained. If None, only the essential columns 
            ('track_id', 'time_point', 'x_coordinate', 'y_coordinate') are extracted, while all other columns are discarded.
            If set to True, all columns from the original input data will be retained.

            *Additional keyword arguments:*

        spatialunits : str, optional
            The spatial units of the input data (e.g., 'nm', 'μm', 'mm', 'cm', 'm'). If not provided, the method will attempt to infer the units from the input metadata.
        
        timeunits : str, optional
            The time units of the input data (e.g., 'ms', 's', 'min', 'h', 'day'). If not provided, the method will attempt to infer the units from the input metadata.
            
        convert_time : str, optional
            If provided, time will be converted from the input time units to the specified target unit.
            If the metadata do not contain time unit information and the time unit is not passed to the function by `timeunits="<value>"`, the method will be skipped.
            Supported units include: 'ms', 's', 'min', 'h', 'day'.

        convert_spatialunits : str, optional
            If provided, spatial coordinates will be converted from the input unit `spatialunits` to the specified target unit. 
            If the metadata does not contain spatial unit information and the spatial unit is not passed to the function by `spatialunits="<value>"`, the method will be skipped.
            If the input units cannot be converted from nor to 'px', the conversion will be skipped.
            Supported units include: 'nm', 'μm', 'mm', 'cm', 'm'.

        ignore_metadata : bool, default False
            If True, the method will ignore any metadata found in the input files. This is useful when the user wants to manually specify metadata or when the input files contain inconsistent or incorrect metadata.

        invert_y : bool, default False
            If True, the method will mirror the y-coordinates across their midpoint - useful for correcting mirrored y-coordinates in exported data.
        
        invert_x : bool, default False
            If True, the method will mirror the x-coordinates across their midpoint - useful for correcting mirrored x-coordinates in exported data.

        merge : Literal['all', 'sets', 'subsets', 'groups', 'subgroups', None], default 'all'
            Specifies how to merge the loaded data:

        split_filename : bool, default False
            If True, the method will split file names during subsubgroup labeling using the `split_filename_pos` and `split_filename_delim` parameters.

        split_filename_pos : Literal['first', 'last'] | int, default 'last'
            Determines how to split file names during subsubgroup labeling when `split_filename` is True.
            Either one of 'first' or 'last' to split at the first or last occurrence of the `split_filename_delim`, or an integer to split at a specific index.

        split_filename_delim : str, default '-'
            The character used to split file names for automatic label extraction when `split_filename` is True.
        ```
        'all'       - merge all data into a single DataFrame (default)
        'sets'      - merge data within each set, but keep sets separate
        'subsets'   - merge data within each subset, but keep subsets separate
        'groups'    - merge data within each group, but keep groups separate
        'subgroups' - merge data within each subgroup, but keep subgroups separate
         None       - do not merge; return data as a dictionary of dictionaries with DataFrames
        ```

        Returns
        -------
        pl.DataFrame
            A single DataFrame containing all loaded data, with condition and replicate labels assigned to each row.
        """
        self.keep = keep_columns
        self.kwargs = map_aliases(kwargs, self.KEYWORD_ALIASES)

        # Per-load metadata container
        self.metadata = InputMetadata()

        self.id_col = colnames['id']
        self.t_col  = colnames['t']
        self.x_col  = colnames['x']
        self.y_col  = colnames['y']

        # Time / transform options (wired as kwargs)
        self.invert_y = kwargs.get('invert_y', False)
        self.invert_x = kwargs.get('invert_x', False)
        self.merge = kwargs.get('merge', 'all')

        # Wrap single file into a list for uniform handling
        if isinstance(from_, FileTree):
            from_ = self._flatten_tree(from_.get('dict'))
        elif isinstance(from_, (str, PathLike)):
            from_ = str(from_)
            if op.splitext(from_.split('?')[0].lower())[1] not in ('.csv', '.xls', '.xlsx', '.xml'):
                from_ = self._tree_from_directory(from_)
            else:
                from_ = [from_]

        if isinstance(from_, list):
            depth = self._max_list_depth(from_)
            leaves = self._iter_list_tree(from_, depth)
        elif isinstance(from_, dict):
            depth = self._max_dict_depth(from_)
            leaves = self._iter_dict_tree(from_, depth)
        else:
            log("`from_` must be a str, PathLike, list, dict or FileTree.", class_='TypeError')

        # Category columns used (bottom-up), 'subsubgroup' is always the file level
        category_order = ['set', 'subset', 'group', 'subgroup', 'subsubgroup']
        used_categories = category_order[:depth]

        leaves = list(leaves)
        self._prefetch([fp for _, fp in leaves if is_remote(fp)])

        records = []
        file_metadata = {}
        ignore_metadata = self.kwargs.get('ignore_metadata', False)
        for labels, filepath in leaves:
            df, raw_metadata = self._read_file(filepath)
            per_file_metadata = self._filter_metadata(raw_metadata)
            if ignore_metadata:
                active_metadata = InputMetadata(
                    spatialunits=self.kwargs.get('spatialunits'),
                    timeunits=self.kwargs.get('timeunits'),
                    columns=set(df.columns),
                )
            else:
                file_metadata.update(per_file_metadata)
                active_metadata = next(
                    iter(per_file_metadata.values()),
                    InputMetadata(),
                )
            df = self._extract(df, active_metadata)

            df = df.with_columns([
                pl.lit(label).alias(cat)
                for cat, label in zip(used_categories, labels)
            ])

            records.append(df)

        self.metadata = InputMetadata(file_metadata=file_metadata)
        result = self._merge(records, used_categories)
        result = calc.assign_track_uid(result)

        return self._attach_metadata(result)


    def _tree_from_directory(self, root_path: str):
        """
        Build a nested tree of file paths from a directory using FileTree.

        Returns a nested dict (keyed by folder/file names). If the directory
        contains only data files (no subfolders), returns a flat list of paths.
        """
        return self._flatten_tree(make_tree(root_path).get('dict'))

    @staticmethod
    def _flatten_tree(tree: dict):
        # If the top level contains only files (no nested dicts), flatten to a list
        if tree and all(not isinstance(v, dict) for v in tree.values()):
            return list(tree.values())

        return tree


    def _attach_metadata(self, result):
        """Attach the per-load InputMetadata object to the merged result."""
        if isinstance(result, pl.DataFrame):
            result = PeregrinInputDF(result, self.metadata)
        elif isinstance(result, dict):
            self._attach_metadata_dict(result)
        return result

    def _attach_metadata_dict(self, node):
        """Attach the per-load InputMetadata object to all DataFrames in the dictionary."""
        for key, val in node.items():
            if isinstance(val, pl.DataFrame):
                node[key] = PeregrinInputDF(val, self.metadata)
            elif isinstance(val, dict):
                self._attach_metadata_dict(val)


    def _merge(self, records: list, used_categories: list):
        """
        Merge extracted per-file DataFrames according to `self.merge`.

        - 'all'        -> single concatenated DataFrame
        - 'sets'       -> dict keyed by set
        - 'subsets'    -> dict keyed by set/subset
        - 'groups'     -> dict keyed down to group
        - 'subgroups'  -> dict keyed down to subgroup
        -  None        -> dict keyed down to subsubgroup (unconcatenated leaves)
        """
        if not records:
            return pl.DataFrame()

        if self.merge == 'all':
            return pl.concat(records, how='diagonal_relaxed')

        merge_levels = {
            'sets': 1,
            'subsets': 2,
            'groups': 3,
            'subgroups': 4,
             None: 5,
        }
        target = merge_levels.get(self.merge)
        if target is None:
            log(f"Invalid <merge> value: {self.merge!r}. Must be one of 'all', 'sets', 'subsets', 'groups', 'subgroups', None.", class_='ValueError')

        full_order = ['set', 'subset', 'group', 'subgroup', 'subsubgroup']
        key_cats = [c for c in full_order[:target] if c in used_categories]

        result = {}
        for df in records:
            keys = [str(df[c][0]) for c in key_cats]

            node = result
            for k in keys[:-1]:
                node = node.setdefault(k, {})

            last = keys[-1]
            if self.merge is None:
                node[last] = df
            else:
                node.setdefault(last, []).append(df)

        if self.merge is not None:
            self._concat_leaves(result)

        return result

    def _concat_leaves(self, node):
        """Recursively concatenate lists of DataFrames stored in a nested dict."""
        for key, val in node.items():
            if isinstance(val, list):
                node[key] = pl.concat(val, how='diagonal_relaxed')
            elif isinstance(val, dict):
                self._concat_leaves(val)


    def _iter_list_tree(self, tree: list, depth: int, labels: tuple = ()):
        """
        Yield (labels, filepath) leaves from a nested list tree.
        Non-file levels are labelled with their 1-based index (as str);
        the file level is labelled with the file's basename.
        """
        if depth == 1:
            for path in tree:
                yield labels + (self._subsubgroup_label(path),), path
        else:
            for i, sub in enumerate(tree):
                yield from self._iter_list_tree(sub, depth - 1, labels + (str(i + 1),))

    def _iter_dict_tree(self, tree, depth: int, labels: tuple = ()):
        """
        Yield (labels, filepath) leaves from a nested dict tree.
        Non-file levels are labelled with their dict key;
        the file level is labelled with the file's basename.
        """
        if depth == 1:
            if isinstance(tree, dict):
                for _, path in tree.items():
                    yield labels + (self._subsubgroup_label(path),), path
            else:  # list of file paths
                for path in tree:
                    yield labels + (self._subsubgroup_label(path),), path
        else:
            for key, sub in tree.items():
                yield from self._iter_dict_tree(sub, depth - 1, labels + (str(key),))
            

    def _max_list_depth(self, obj):
        if not isinstance(obj, list) or not obj:
            return 0
        return 1 + self._max_list_depth(obj[0])

    def _max_dict_depth(self, d):
        if not isinstance(d, dict) or not d:
            return 0
        return 1 + max(self._max_dict_depth(v) for v in d.values())


    def _subsubgroup_label(self, path: str) -> str:
        """
        Derive the subsubgroup (file-level) label from a file path.
        """
        name = op.basename(path)
        stem, _ = op.splitext(name)

        if not self.kwargs.get('split_filename', False):
            return name

        sep = self.kwargs.get('split_filename_delim', '-')
        how = self.kwargs.get('split_filename_pos', 'last')

        if isinstance(how, int):
            parts = stem.split(sep)
            if -len(parts) <= how < len(parts):
                return parts[how]
            return stem  # index out of range -> fall back to full stem

        if how == 'first':
            return stem.split(sep, 1)[0]

        if how == 'last':
            return stem.rsplit(sep, 1)[-1] if sep in stem else stem

        return stem


    def _extract(self, df: pl.DataFrame, metadata: InputMetadata) -> pl.DataFrame:
        """
        Extract the essential columns from the DataFrame, cast them to Float64,
        handle optional retention of additional columns, drop nulls, and apply
        any specified transformations (invert axes, standardize names, convert
        spatial and temporal data).
        """

        essential = [self.id_col, self.t_col, self.x_col, self.y_col]

        if not all(col in df.columns for col in essential):
            missing = [col for col in essential if col not in df.columns]
            log(f"Missing columns: {missing}", class_='NotFoundError')

        if self.keep is None:
            df = df.select([
                pl.col(c).cast(pl.Float64, strict=False) for c in essential
            ])
        else:
            if isinstance(self.keep, bool):
                self.keep = list(df.columns)
            elif not isinstance(self.keep, list):
                self.keep = [self.keep]
                
            df = df.select(essential + self.keep).with_columns([
                pl.col(c).cast(pl.Float64, strict=False) for c in essential
            ])
            df = self._py_numeric_df(df)

        df = df.drop_nulls(subset=essential)
        
        if self.invert_y:
            y_mid = (df[self.y_col].min() + df[self.y_col].max()) / 2
            df = df.with_columns((2 * y_mid - pl.col(self.y_col)).alias(self.y_col))
        if self.invert_x:
            x_mid = (df[self.x_col].min() + df[self.x_col].max()) / 2
            df = df.with_columns((2 * x_mid - pl.col(self.x_col)).alias(self.x_col))
            
        df = self._standname(df, self.id_col, self.t_col, self.x_col, self.y_col)

        if self.kwargs.get('convert_spatialunits', None) not in (None, ""):
            df = self._convert_spatial(df, metadata)
        if self.kwargs.get('convert_timeunits', None) not in (None, ""):
            df = self._convert_time(df, metadata)
         
        return df


    def _read_file(self, filepath: str) -> Tuple[pl.DataFrame, dict]:

        _, ext = op.splitext(str(filepath).lower().split('?')[0])

        match ext:
            case '.xml':
                return self._read_trackmate_xml(filepath)
            case '.csv' | '.xls' | '.xlsx':
                return self._read_table(filepath, ext)
            case _:
                log(f"Unsupported file format: {ext}. Supported formats include: .csv, .xls, .xlsx, .xml", class_='FileFormatError')


    # GitHub raw URLs pinned to a commit SHA never change content -> cache them forever.
    _IMMUTABLE_URL = re.compile(r'^https://raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{40}/')

    def _cache_path(self, url: str) -> str:
        """Ensure a remote file is in the on-disk cache and return its local path."""
        try:
            return ensure_cached(url, immutable=bool(self._IMMUTABLE_URL.match(url)))
        except Exception as e:
            log(f"Could not download {url}: {e}", class_='FileImportError')

    def _prefetch(self, urls: list):
        """
        Download all remote files concurrently into the on-disk cache.

        Only the local file paths are kept in memory; the file bytes are read
        back from disk one at a time by `_read_file`, so peak memory stays at
        roughly a single file rather than the whole dataset.
        """
        self._remote_paths = {}
        if not urls:
            return

        with ThreadPoolExecutor(max_workers=min(16, len(urls))) as pool:
            self._remote_paths = dict(zip(urls, pool.map(self._cache_path, urls)))

    def _fetch(self, filepath):
        """Return a local path for a file; remote files are served from the on-disk cache."""
        if not is_remote(filepath):
            return filepath

        return getattr(self, '_remote_paths', {}).get(filepath) or self._cache_path(filepath)

    def _read_trackmate_xml(self, filepath) -> Tuple[pl.DataFrame, dict]:
        """Parse a TrackMate project XML and return spots and a merged metadata dict."""
        source = self._fetch(filepath)
        root = ET.parse(source).getroot()
        model = root.find('Model')

        spatialunits = model.attrib.get('spatialunits')
        timeunits = model.attrib.get('timeunits')

        dim_to_unit = {
            'POSITION': spatialunits, 'LENGTH': spatialunits,
            'TIME': timeunits, 'VELOCITY': f'{spatialunits}/{timeunits}',
            'RATE': f'1/{timeunits}', 'ANGLE_RATE': f'rad/{timeunits}',
            'INTENSITY': 'counts', 'ANGLE': 'rad',
            'QUALITY': 'quality', 'NONE': '', 'COST': '', 'STRING': '',
        }

        # feature -> unit, from <FeatureDeclarations>
        metadata = {}
        feature_declarations = model.find('FeatureDeclarations')
        if feature_declarations is not None:
            for category in feature_declarations:
                for feat in category:
                    metadata[feat.attrib['feature']] = dim_to_unit.get(feat.attrib.get('dimension'))

        # spots -> one DataFrame straight from the attribute dicts
        rows = [
            spot.attrib
            for frame in model.find('AllSpots')
            for spot in frame
        ]
        df = pl.DataFrame(rows)
        df = df.with_columns(pl.col('ID').cast(pl.Int64))
        num_cols = [c for c in df.columns if c not in ('name', 'ID')]
        df = df.with_columns([
            pl.col(c).cast(pl.Float64, strict=False) for c in num_cols
        ])

        # tag each spot with its TRACK_ID via the track edges
        src_ids, trk_ids = [], []
        for track in model.find('AllTracks'):
            tid = int(track.attrib['TRACK_ID'])
            for edge in track:
                a = edge.attrib
                src_ids += [a['SPOT_SOURCE_ID'], a['SPOT_TARGET_ID']]
                trk_ids += [tid, tid]

        if src_ids:
            mapping = (
                pl.DataFrame({
                    'ID': np.asarray(src_ids, dtype=np.int64),
                    'TRACK_ID': np.asarray(trk_ids, dtype=np.int64),
                })
                .unique(subset='ID', keep='first')
            )
            df = df.join(mapping, on='ID', how='left')
        else:
            df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias('TRACK_ID'))

        # move TRACK_ID to the first column
        df = df.select(['TRACK_ID'] + [c for c in df.columns if c != 'TRACK_ID'])

        # merge image calibration into the same metadata dict
        image_data = root.find('Settings/ImageData')
        if image_data is not None:
            metadata.update(image_data.attrib)

        metadata['spatialunits'] = spatialunits if self.kwargs.get('spatialunits', None) is None else self.kwargs.get('spatialunits')
        metadata['timeunits'] = timeunits if self.kwargs.get('timeunits', None) is None else self.kwargs.get('timeunits')
        metadata['timeinterval'] = self._calculate_time_interval(df) if self.t_col in df.columns else float('nan')
        metadata['nframes'] = df[self.t_col].n_unique() if self.t_col in df.columns else None
        metadata['columns'] = df.columns

        return df, {op.basename(str(filepath)): metadata}

    def _read_table(self, filepath, ext, *, metadata_row_index=2, skiprows=4,
                    encodings=("utf-8", "cp1252", "latin1", "iso8859_15"), **kwargs) -> Tuple[pl.DataFrame, dict]:
        try:
            source = self._fetch(filepath)

            if ext in ('.xls', '.xlsx'):
                column_names, units_row, df = self._read_excel_parts(
                    source, metadata_row_index, skiprows
                )
                metadata = {op.basename(str(filepath)): self._build_metadata(df, column_names, units_row)}
                return df, metadata

            # CSV path: try multiple encodings
            for enc in encodings:
                try:
                    if isinstance(source, io.BytesIO):
                        source.seek(0)
                    header = pl.read_csv(source, n_rows=0, encoding=enc)
                    column_names = header.columns

                    metadata_row = None
                    if metadata_row_index is not None:
                        if isinstance(source, io.BytesIO):
                            source.seek(0)
                        meta_df = pl.read_csv(
                            source, skip_rows=metadata_row_index, n_rows=1,
                            encoding=enc, has_header=True
                        )
                        metadata_row = list(meta_df.row(0)) if meta_df.height else None

                    if isinstance(source, io.BytesIO):
                        source.seek(0)
                    df = pl.read_csv(
                        source,
                        skip_rows=skiprows,
                        has_header=False,
                        new_columns=column_names,
                        encoding=enc,
                        infer_schema_length=10000,
                        ignore_errors=True,
                    )

                    metadata = {op.basename(str(filepath)): self._build_metadata(df, column_names, metadata_row)}
                    return df, metadata

                except UnicodeDecodeError:
                    continue

            log(f"Failed to decode CSV file: {filepath}. Tried encodings: {encodings}.", class_='FileFormatError')
        except Exception as e:
            log(f"Failed to read file: {filepath}. Error: {str(e)}", class_='FileImportError')


    def _read_excel_parts(self, filepath, metadata_row_index, skiprows) -> Tuple[List[str], Optional[List[str]], pl.DataFrame]:
        """Read header, units row, and data body from an Excel file."""
        header = pl.read_excel(filepath, read_options={"n_rows": 0})
        column_names = header.columns

        metadata_row = None
        if metadata_row_index is not None:
            meta_df = pl.read_excel(
                filepath,
                read_options={"skip_rows": metadata_row_index, "n_rows": 1, "has_header": False},
            )
            metadata_row = list(meta_df.row(0)) if meta_df.height else None

        df = pl.read_excel(
            filepath,
            read_options={"skip_rows": skiprows, "has_header": False, "new_columns": column_names},
        )
        return column_names, metadata_row, df


    def _build_metadata(self, df: pl.DataFrame, column_names, metadata_row) -> Dict[str, Optional[str]]:
        """Build a {column: unit} mapping from a raw metadata row."""
        metadata = {}
        if metadata_row is None:
            return {col: None for col in column_names}

        for col, u in zip(column_names, metadata_row):
            if isinstance(u, str):
                u = u.strip()
                if u.startswith('(') and u.endswith(')'):
                    u = u[1:-1]
            else:
                u = ''
            metadata[col] = u

        metadata['spatialunits'] = metadata.get(self.x_col, '') if self.kwargs.get('spatialunits', None) is None else self.kwargs.get('spatialunits')
        metadata['timeunits'] = metadata.get(self.t_col, '') if self.kwargs.get('timeunits', None) is None else self.kwargs.get('timeunits')
        metadata['timeinterval'] = self._calculate_time_interval(df)
        metadata['nframes'] = df[self.t_col].n_unique()
        metadata['columns'] = column_names

        return metadata


    def _calculate_time_interval(self, df: pl.DataFrame) -> Optional[float]:
        t = (
            df[self.t_col]
            .cast(pl.Float64, strict=False)
            .drop_nulls()
            .unique()
            .sort()
            .to_numpy()
        )
        timeintervals = np.diff(t)

        if timeintervals.size == 0:
            return float('nan')
        else:
            positive = timeintervals[timeintervals > 0]
            base = float(positive.min()) if positive.size else float(timeintervals.min())

            if base > 0:
                ratios = timeintervals / base
                is_regular = np.all(np.isclose(ratios, np.round(ratios), atol=1e-6))
            else:
                is_regular = False

            if is_regular:
                return base
            else:
                result = float(np.median(timeintervals))
                log(f"Non-uniformly spaced time point data -> will probably lead to incorrect data computation.\n"
                    f"Observed time steps:\n{np.unique(timeintervals)}\nUsing: {result}", class_='DataLoaderWarning')
                return result


    def get_columns(self, path: str) -> List[str]:
        """
        Returns a list of column names from the DataFrame.
        """
        df, _ = self._read_file(path)
        return df.columns
    

    def match_columns(self, columns: List[str], find: List[str]) -> str:
        """
        Looks for matches with any of the provided strings.
        - First tries exact matches.
        - Then checks if the column starts with any of given terms.
        - Finally checks if any term is a substring of the column name.
        If no match is found, returns None.
        """

        normalized_columns = [
            (col, str(col).replace('', ' ').strip().lower() if col is not None else '') for col in columns
        ]
        for col, norm_col in normalized_columns:
            for look in find:
                if norm_col == look.lower():
                    return col
                
        for col, norm_col in normalized_columns:
            for look in find:
                if norm_col.startswith(look.lower()):
                    return col
                
        for col, norm_col in normalized_columns:
            for look in find:
                if look.lower() in norm_col:
                    return col
        return None
    
    
    def _py_numeric_df(self, df: pl.DataFrame) -> pl.DataFrame:
        """Attempt to cast every column to Float64, keeping the original
        column when the cast would lose data (non-numeric columns)."""
        exprs = []
        for col in df.columns:
            casted = df[col].cast(pl.Float64, strict=False)
            # only convert if no new nulls were introduced
            if casted.null_count() == df[col].null_count():
                exprs.append(casted.alias(col))
        if exprs:
            df = df.with_columns(exprs)
        return df


    def _clean_name(self, name: str) -> str:
        name = str(name)
        name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
        name = name.strip().lower()
        return name
    

    def _standname(self, df: pl.DataFrame, id_col: str, t_col: str, x_col: str, y_col: str) -> pl.DataFrame:
        return df.rename({id_col: 'track_id', t_col: 'time_point', x_col: 'x_coordinate', y_col: 'y_coordinate'})


    def _convert_spatial(
        self,
        df: pl.DataFrame,
        metadata: InputMetadata,
    ) -> pl.DataFrame:
        if metadata.spatialunits in (None, ""):
            log("No spatial units found in imported files. Please specify the spatial units using <spatialunits = 'unit'>.", class_='DataLoaderWarning')
            return df
        
        from_unit = metadata.spatialunits
        to_unit = self.kwargs.get('convert_spatialunits')

        if from_unit is None or to_unit is None:
            log(f"Unsupported spatial conversion: {from_unit} -> {to_unit}. Skipping conversion.", class_='DataLoaderWarning')
            return df

        from_unit = get_alias(from_unit, SPATIALUNITS_ALIASES)
        to_unit = get_alias(to_unit, SPATIALUNITS_ALIASES)

        if from_unit == to_unit:
            return df

        factor = calc.get_unit_conversion_factor(from_unit, to_unit)
        if factor is None:
            log(
                f"Unsupported spatial conversion: {from_unit} -> {to_unit}. "
                "Skipping conversion.",
                class_='DataLoaderWarning',
            )
            return df

        df = df.with_columns([
            (pl.col("x_coordinate") * factor).alias("x_coordinate"),
            (pl.col("y_coordinate") * factor).alias("y_coordinate"),
        ])

        metadata.spatialunits = to_unit

        return df
    

    def _convert_time(
        self,
        df: pl.DataFrame,
        metadata: InputMetadata,
    ) -> pl.DataFrame:

        if metadata.timeunits in (None, ""):
            log("No time units found in imported files. Please specify the time units using <timeunits = 'unit'>.", class_='DataLoaderWarning')
            return df
        
        from_unit = metadata.timeunits
        to_unit = self.kwargs.get('convert_timeunits')

        if from_unit is None or to_unit is None:
            log(f"Unsupported time conversion: {from_unit} -> {to_unit}. Skipping conversion.", class_='DataLoaderWarning')
            return df

        from_unit = get_alias(from_unit, TIMEUNITS_ALIASES)
        to_unit = get_alias(to_unit, TIMEUNITS_ALIASES)

        if from_unit == to_unit:
            return df

        factor = calc.get_unit_conversion_factor(from_unit, to_unit)
        if factor is None:
            log(
                f"Unsupported time conversion: {from_unit} -> {to_unit}. "
                "Skipping conversion.",
                class_='DataLoaderWarning',
            )
            return df

        df = df.with_columns((pl.col("time_point") * factor).alias("time_point"))

        if metadata.timeinterval is not None:
            metadata.timeinterval *= factor
        metadata.timeunits = to_unit

        return df
    

    def _filter_metadata(
        self,
        metadata: Dict[str, dict],
    ) -> Dict[str, InputMetadata]:
        """Convert each reader's metadata mapping to an InputMetadata object."""
        return {
            file_name: InputMetadata(
                spatialunits=meta.get('spatialunits'),
                timeunits=meta.get('timeunits'),
                timeinterval=meta.get('timeinterval'),
                nframes=meta.get('nframes'),
                columns=set(meta.get('columns') or ()),
            )
            for file_name, meta in metadata.items()
        }


load_data = DataLoader().load_data
get_columns = DataLoader().get_columns
match_columns = DataLoader().match_columns