<h1 align="center" >
  <p> Project is currently under development. </p>
  <a href="https://branislavmodriansky.github.io/peregrin/index.html" target="_blank" rel="noopener noreferrer">Peregrin website</a>
</h1>

## Interactive track filtering

Notebook filters use `polars`, `numpy`, and `anywidget` (`pip install anywidget`).
The input must contain one row per non-null, unique `track_uid` and numeric
metric columns.

```python
from peregrin import filter

selector = filter(tracks, "speed_sd", "track_displacement")
selector.display(cmap="iceshine", figsize=(6, 6), resample_n=5000)
```

The `figsize` argument is `(width, height)` in inches and defaults to `(6, 3)`
for 1D and `(6, 6)` for 2D. Continuous colormaps include `viridis`,
`iceshine`, and `cherry`, plus their `_r` reversed variants.
Other palette data is adapted from Timothy Gebhard's
[js-colormaps](https://github.com/timothygebhard/js-colormaps).

Use `log=True` for both axes, or `log="x"` / `log="y"` for one axis.
The default is linear (`log=False`). In a histogram only x can be logarithmic;
the count axis is always linear. Nonfinite values and nonpositive values on
logarithmic axes are excluded from the plot and active gates with a warning.
Selections remain in original data units.

Style plots with `hist_kw={"bins": 40}`, or
`scatter_kw={"size": 3, "alpha": 0.7, "marker": "o"}`. Supported markers
are `o`, `s`, `^`, `v`, `<`, `>`, `D`, `d`, `x`, `+`, `.`, and `*`.
Use `background`, `grid`, `grid_color`, and `grid_width` to style the axes.
Colors accept Matplotlib color strings.

`calculator.get_range(data, metric, extend=lambda a: ...)` accepts a callable
that returns padding in the same units as `data`; pass two callables for
different lower and upper padding. The filter uses 5% of the data span per
side, calculated in log space for logarithmic axes. Scatter colors use a
continuous 2D Gaussian density estimate based on the displayed sample rather
than the padded axes.
Set `scatter_kw={"bw": 1.5}` to multiply the automatic bandwidth by 1.5;
larger values smooth the density more. The default multiplier is 1.

In the plot, click to add polygon vertices and click the first vertex to close
the gate. Drag a vertex to move it, click it to remove it (at least three must
remain), or click an edge or outside the shape to add one. Drag inside the
polygon to move it. For a 1D filter, omit the second metric and drag across
the histogram to select a range. Drag inside the range to move it, drag either
bound to adjust it, or click outside to move the nearest bound. Scroll to zoom;
Shift+drag or middle-drag pans the view. **Reset view** restores the original
axes without changing the selection; **Refresh** also clears the selection.
**Remove selection** (or Escape while the chart is focused) clears a span or
polygon, including an unfinished polygon, without resetting the view.
Dragged bounds and vertices stay within the visible axes. A fully visible 1D
span stops at the edges without changing width; a moved polygon keeps its
shape and its vertex-average stays within the axes. Zooming or panning does
not change the selection, and off-screen handles cannot be grabbed directly.

The histogram uses up to 50,000 sampled tracks by default; the 2D plot uses
up to 5,000. Set `resample_n` to change the sample size. The gate always
applies to every track, not just the sample.
After the selection has stopped changing for 250 ms, `selector.ids` contains
the selected `track_uid` values. In a subsequent notebook cell:

```python
selected_tracks = selector.apply(tracks)
selected_spots = selector.apply(spots)  # also works with repeated track IDs
```

Before a selection, `apply` returns its input unchanged. Invalid metric values
are excluded by an active gate. The selector retains only the IDs and metric
columns, not the complete input dataframe. Use `auto_apply=False` to defer
computing selected IDs until `apply(df)`; while pending, `ids` logs a message
and returns the last applied IDs. Set `debounce_ms` to change the delay.
The current data-coordinate bounds are available through `selector.selection`;
they can also be restored with `selector.set_selection(...)`.
Use `selector.display(show=False)` to create the widget without displaying it.
If required columns are missing or track IDs are null, nonfinite, or duplicated,
the filter logs the issue and `selector.is_valid` is false. An invalid selector
does not display a widget, and `ids` and `apply()` return `None`.
Invalid plot options are logged and replaced with their defaults; the widget
also shows a notice describing the fallback.

The widget requires a live notebook kernel. For local development, run
`python filter_playground_server.py` from the repository root and open
`filter-playground.html` with Live Server on localhost. The playground exposes
filter and plot options and shows the applied tracks in pages of 50. With
automatic application off, use **Apply selection** to update the table.
Compatible gates persist when options or generated data change; an
incompatible log scale clears the gate with a warning. Unexpected playground
errors show their source file, line, and traceback. The local API exposes these
details to local clients, so do not expose it to untrusted users.