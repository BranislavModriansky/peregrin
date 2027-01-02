from pathlib import Path

import anywidget
import traitlets


class FilterWidget(anywidget.AnyWidget):
    _esm = Path(__file__).with_name("_filter.js")
    _css = Path(__file__).with_name("_filter.css")

    plot = traitlets.Dict().tag(sync=True)
    selection = traitlets.Dict(default_value={}).tag(sync=True)
    selected_count = traitlets.Int().tag(sync=True)
    error = traitlets.Unicode().tag(sync=True)
