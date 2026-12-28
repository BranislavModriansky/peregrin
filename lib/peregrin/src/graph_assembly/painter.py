from __future__ import annotations

import colorsys
from dataclasses import dataclass
import re
from typing import Any, Iterable, Optional, Tuple, Literal

import seaborn as sns
import numpy as np
import polars as pl
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from matplotlib.transforms import Bbox

from ..messages import log

from .params import GraphParams as GP
from ..utils import ensure_polars


HEX_TYPE = np.array([f"{i:02x}" for i in range(256)], dtype="<U2")

HEX_PATTERN = re.compile(
    r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|"
    r"[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$",
    re.IGNORECASE
)
RGB_PATTERN = re.compile(
    r"^rgb\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*\)$",
    re.IGNORECASE
)
RGBA_PATTERN = re.compile(
    r"^rgba\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*\)$",
    re.IGNORECASE
)
HSL_PATTERN = re.compile(
    r"^hsl\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*\)$",
    re.IGNORECASE)

HSLA_PATTERN = re.compile(
    r"^hsla\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*,"
    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)%?)\s*\)$",
    re.IGNORECASE)

OKLCH_PATTERN = re.compile(
    r"^oklch\(\s*"
    r"(?:\d*\.?\d+%?|\d*\.?\d+)"
    r"\s+\d*\.?\d+\s+[-+]?\d*\.?\d+"
    r"(?:deg|rad|grad|turn)?"
    r"(?:\s*/\s*\d*\.?\d+%?)?"
    r"\s*\)$",
    re.IGNORECASE
)

_COLOR_PATTERNS = {
    "hex": HEX_PATTERN,
    "rgb": RGB_PATTERN,
    "rgba": RGBA_PATTERN,
    "hsl": HSL_PATTERN,
    "hsla": HSLA_PATTERN,
    "oklch": OKLCH_PATTERN,
}





def _channel_in_range(channel: str) -> bool:
    if channel.endswith("%"):
        return 0.0 <= float(channel[:-1]) <= 100.0
    return 0.0 <= float(channel) <= 255.0

def _alpha_in_range(alpha: str) -> bool:
    if alpha.endswith("%"):
        return 0.0 <= float(alpha[:-1]) <= 100.0
    return 0.0 <= float(alpha) <= 1.0


def get_color_format(color: str, ignore_errors=False) -> Optional[str]:
    """
    Detect the color format.

    Returns
    -------
    str | None 
        'hex', 'rgb', 'rgba', 'hsl', 'hsla', 'oklch' or None if format could not be detected.
    """
    if not isinstance(color, str):
        if not ignore_errors:
            log(f"<color> must be a string, got {type(color).__name__}({color}).", class_='TypeError')
        return None

    color = color.strip()

    for color_format, pattern in _COLOR_PATTERNS.items():
        if pattern.match(color):
            if all(_channel_in_range(c) for c in pattern.match(color).groups()):
                return color_format
            if not ignore_errors:
                expected = ""
                if color_format == "hex":
                    expected = "valid hex digits (0-9, a-f) in #RGB(A) or #RRGGBB(AA) format"
                elif color_format == "rgb":
                    expected = "0-255 or 0%-100% for each RGB channel"
                elif color_format == "rgba":
                    expected = "0-255 or 0%-100% for RGB channels, and 0-1 or 0%-100% for alpha"
                elif color_format == "hsl":
                    expected = "hue (0-360), saturation (0%-100%), and lightness (0%-100%)"
                elif color_format == "hsla":
                    expected = "hue (0-360), saturation (0%-100%), lightness (0%-100%), and alpha (0-1 or 0%-100%)"
                elif color_format == "oklch":
                    expected = "lightness (0-1 or 0%-100%), chroma (0-0.4 or 0%-100%), hue (0-360), and optional alpha (0-1 or 0%-100%)"
                log(f"<color> matches the {color_format} format: '{color}', but values are out of range -> expected: {expected}.", class_='OutOfBoundsError')
            return None
    return None


def is_color_code(value, ignore_errors=False):
    if not isinstance(value, str):
        return False
    s = value.strip()
    if mcolors.is_color_like(s):
        return True

    if get_color_format(s, ignore_errors=ignore_errors) is not None:
        return True
    return False


def _parse_alpha(value: str) -> float:
    """Parse a CSS alpha value (0-1 or 0%-100%) into a 0-1 float."""
    alpha = float(value[:-1]) / 100 if value.endswith("%") else float(value)
    if not 0 <= alpha <= 1:  # also rejects NaN and inf
        raise ValueError(f"Alpha value is out of range: {value!r}")
    return alpha

def _parse_rgb_channel(value: str) -> float:
    """Parse a CSS RGB channel (0-255 or 0%-100%) into a 0-1 float."""
    is_percent = value.endswith("%")
    number = float(value[:-1] if is_percent else value)
    maximum = 100 if is_percent else 255
    if not 0 <= number <= maximum:
        kind = "percentage" if is_percent else "channel"
        raise ValueError(f"RGB {kind} is out of range: {value!r}")
    return number / maximum

def _parse_hsl(hue_text: str, saturation_text: str, lightness_text: str):
    """Parse CSS HSL components into 0-1 RGB channels."""
    if hue_text.endswith("%"):
        raise ValueError("HSL hue must be specified in degrees.")

    components = []
    for name, text, maximum in (
        ("hue", hue_text, 360),
        ("saturation", saturation_text, 100),
        ("lightness", lightness_text, 100),
    ):
        number = float(text.rstrip("%"))
        if not 0 <= number <= maximum:
            raise ValueError(f"HSL {name} is out of range: {text!r}")
        components.append(number)

    hue, saturation, lightness = components
    return colorsys.hls_to_rgb((hue % 360) / 360, lightness / 100, saturation / 100)

def _parse_color_string(color: str):
    """Return ((r, g, b, a), has_alpha) for a color string."""
    text = color.strip()
    if text.lower() == "transparent":
        return (0.0, 0.0, 0.0, 0.0), True

    if match := RGB_PATTERN.fullmatch(text) or RGBA_PATTERN.fullmatch(text):
        values = match.groups()
        rgb = tuple(_parse_rgb_channel(value) for value in values[:3])
    elif match := HSL_PATTERN.fullmatch(text) or HSLA_PATTERN.fullmatch(text):
        values = match.groups()
        rgb = _parse_hsl(*values[:3])
    else:
        # Hex codes, named colors, etc. are left to Matplotlib.
        has_alpha = bool(HEX_PATTERN.fullmatch(text)) and len(text) in (5, 9)
        return mcolors.to_rgba(text), has_alpha

    has_alpha = len(values) == 4
    alpha = _parse_alpha(values[3]) if has_alpha else 1.0
    return (*rgb, alpha), has_alpha

def _parse_color_sequence(color):
    """Return ((r, g, b, a), has_alpha) for an RGB(A) sequence."""
    values = tuple(float(value) for value in color)

    # Any channel above 1 means the RGB values are on the 0-255 scale.
    divisor = 255 if any(value > 1 for value in values[:3]) else 1
    if not all(0 <= value <= divisor for value in values[:3]):
        raise ValueError("RGB channels must be between 0 and 1 or between 0 and 255.")
    rgb = tuple(value / divisor for value in values[:3])

    if len(values) == 3:
        return (*rgb, 1.0), False

    # Alpha's scale is detected independently of the RGB scale.
    alpha = values[3] / 255 if values[3] > 1 else values[3]
    if not 0 <= alpha <= 1:
        raise ValueError("RGBA alpha must be between 0 and 1 or between 0 and 255.")
    return (*rgb, alpha), True

def convert_color(
    color: Any,
    to: Literal["hex", "rgb", "rgba", "hsl", "hsla"] = "hex",
    a: Optional[float] = None,
) -> (
    str
    | tuple[int, int, int]
    | tuple[int, int, int, float]
    | tuple[float, float, float]
    | tuple[float, float, float, float]
):
    """Convert a Matplotlib or CSS color into the requested color format.

    ``rgb`` values are integer channels in the 0-255 range. ``hsl`` values
    are hue in degrees and saturation/lightness percentages. Alpha, when
    returned, is a float in the 0-1 range. ``a`` overrides the input alpha.
    """
    if to not in {"hex", "rgb", "rgba", "hsl", "hsla"}:
        raise ValueError(f"Unsupported output color format: {to!r}")

    if a is not None:
        a = float(a)
        if not 0 <= a <= 1:
            raise ValueError("Alpha must be a finite number between 0 and 1.")

    if mcolors.is_color_like(color):
        rgba, has_alpha = mcolors.to_rgba(color), False
    elif isinstance(color, str):
        rgba, has_alpha = _parse_color_string(color)
    elif isinstance(color, (tuple, list, np.ndarray)) and len(color) in (3, 4):
        rgba, has_alpha = _parse_color_sequence(color)
    else:
        rgba, has_alpha = mcolors.to_rgba(color), False

    if a is not None:
        rgba, has_alpha = (*rgba[:3], a), True

    if to == "hex":
        return mcolors.to_hex(rgba, keep_alpha=has_alpha)

    red, green, blue, alpha = rgba
    if to in ("rgb", "rgba"):
        rgb = tuple(round(channel * 255) for channel in (red, green, blue))
        return rgb if to == "rgb" else (*rgb, alpha)

    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    hsl = (hue * 360, saturation * 100, lightness * 100)
    return hsl if to == "hsl" else (*hsl, alpha)


def determine_color_type(color: Any) -> str:
    """
    Determine the type of a given color.

    Parameters
    ----------
    color : Any
        Color object.

    Returns
    -------
    str
        One of `'qn_cmap'`, `'ql_cmap'`, `'single'`, or `'unknown'`.
    """
    if isinstance(color, str):
        if color in Dyes.quantitative_cmaps:
            return 'qn_cmap'
        if color in Dyes.qualitative_cmaps:
            return 'ql_cmap'
        color = color.strip()
    if mcolors.is_color_like(color):
        return 'single'
    return 'unknown'


def determine_brightness(color: Any, out_type: type[float] | type[int] | type[bool] | type[str] = float) -> float | int | bool | str:
    r, g, b = convert_color(color, to="rgb")

    if 0.299 * r + 0.587 * g + 0.114 * b > 127.5:
        if out_type is str:
            return "bright"
        return out_type(1.0)
    if out_type is str:
        return "dark"
    return out_type(0.0)

def is_dark(color: Any) -> bool:
    return not determine_brightness(color, out_type=bool)



@dataclass(frozen=True)
class Dyes:
    """
    Class holding color options, including predefined color maps and palettes.
    """

    # Custom quantitative color maps:
    cherry = (
        '#fffcfc', 
        '#f8a2c5', 
        '#be2739', 
        '#4d0000', 
        '#1a0000'
    )
    iceshine = (
        '#002288', 
        '#2555bd', 
        '#3e73ce', 
        '#608dce', 
        '#a0a376', 
        '#bdb74b', 
        '#cfc532', 
        '#eadd24', 
        '#ffee00', 
        '#fcf4ec'
    )
    # Custom qualitative color maps:
    oceanpm = (
        '#093190', 
        '#97220a', 
        '#197fdf', 
        '#c39407', 
        '#799adc', 
        '#ead40c'
    )
    tab_extended = (
        '#1f77b4', 
        '#fc9b46', 
        '#2ca02c', 
        '#d62728', 
        '#9467bd', 
        '#884639',
        '#e377c2', 
        '#7f7f7f', 
        '#bcbd22', 
        '#17becf', 
        '#003f5c', 
        '#f2c94c',
        '#b3157c', 
        '#1b7837', 
        '#ff542e', 
        '#2f2f2f'
    )

    cherry_r = tuple(reversed(cherry))
    iceshine_r = tuple(reversed(iceshine))

    custom_cmaps_qn = ("iceshine", "iceshine_r", "cherry", "cherry_r")
    custom_cmaps_ql = ("oceanpm", "tab_extended")
    custom_cmaps = (*custom_cmaps_ql, *custom_cmaps_qn)

    _base_quantitative_cmaps = (
        'gist_grey', 'gist_yarg', 'viridis', 'cividis', 'plasma', 'inferno',
        'magma', 'gist_heat', 'hot', 'afmhot', 'copper', 'Wistia', 'pink',
        'bone', 'spring', 'summer', 'autumn', 'winter', 'cool', 'ocean',
        'gist_earth', 'terrain', 'cubehelix', 'CMRmap', 'gnuplot2', 'gnuplot',
        'gist_stern', 'nipy_spectral', 'gist_ncar', 'brg', 'jet', 'turbo',
        'rainbow', 'gist_rainbow', 'twilight', 'twilight_shifted', 'hsv',
        'Purples', 'Blues', 'Greens', 'Oranges', 'Reds', 'YlOrBr', 'YlOrRd',
        'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn',
        'BuGn', 'YlGn', 'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu',
        'RdYlBu', 'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic',
        'berlin', 'managua', 'vanimo',  # vanimo is only available in matplotlib >= 3.10
    )

    _quantitative = ["iceshine", "iceshine_r", "cherry", "cherry_r"]

    for cmap_ in _base_quantitative_cmaps:
        # Skip maps missing from the installed matplotlib version
        if cmap_ not in mpl.colormaps:
            continue
        _quantitative.append(cmap_)
        # Append the reversed colormap if available
        if f"{cmap_}_r" in mpl.colormaps: 
            _quantitative.append(f"{cmap_}_r")

    quantitative_cmaps = tuple(dict.fromkeys(_quantitative))
    del _base_quantitative_cmaps, _quantitative

    qualitative_cmaps_matplotlib = ('Pastel1', 'Pastel2', 'Paired', 'Accent', 'okabe_ito', 'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c')
    qualitative_cmaps_seaborn = ("deep", "muted", "bright", "pastel", "dark", "colorblind", "husl", "hsl")
    qualitative_cmaps = (*custom_cmaps_ql, *qualitative_cmaps_matplotlib, *qualitative_cmaps_seaborn)

    cmaps = (*quantitative_cmaps, *qualitative_cmaps)


class ColorGenerator:

    @classmethod
    def random_color(
        cls, 
        n: Optional[int] = 1,
        *, 
        code: str = "hex", 
        a: float = 1.0, 
        **kw
    ) -> np.ndarray:

        if not isinstance(n, int) or n < 1:
            log("n must be a positive integer.", fmt="error", class_='ColorGeneratorError')
        rng = np.random.default_rng(kw.get("seed", 42))
        rgb = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
        return cls._color_value(rgb, code=code, a=a)


    @classmethod
    def random_grey(
        cls, 
        n: Optional[int] = 1,
        *, 
        code: str = "hex",
        a: float = 1.0, 
        **kw
    ) -> np.ndarray:
        
        if not isinstance(n, int) or n < 1:
            log("n must be a positive integer.", fmt="error", class_='ColorGeneratorError')
        rng = np.random.default_rng(kw.get("seed", 42))
        grey = rng.integers(0, 240, size=(n, 1), dtype=np.uint8)
        rgb = np.repeat(grey, 3, axis=1)
        return cls._color_value(rgb, code=code, a=a)

    @classmethod
    def _color_value(
        cls, 
        rgb: np.ndarray, 
        *, 
        code: str = "hex",
        a: float = 1.0
    ) -> np.ndarray:
        
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.ndim == 1:
            rgb = rgb.reshape(1, -1)
        alpha = float(np.clip(a, 0.0, 1.0))
        match code:
            case "hex":
                alpha_hex = np.full((rgb.shape[0], 1), round(alpha * 255), dtype=np.uint8)
                rgba = np.hstack((rgb, alpha_hex))
                parts = HEX_TYPE[rgba]
                out = np.char.add("#", parts[:, 0])
                out = np.char.add(out, parts[:, 1])
                out = np.char.add(out, parts[:, 2])
                out = np.char.add(out, parts[:, 3])
                return out
            case "rgb":
                return np.array([f"rgb({r}, {g}, {b})" for r, g, b in rgb], dtype=object)
            case "rgba":
                return np.array([f"rgba({r}, {g}, {b}, {alpha})" for r, g, b in rgb], dtype=object)
            case _:
                log(f"Unsupported color code '{code}'. Use one of: 'hex', 'rgb', 'rgba'.", fmt="error", class_='InvalidParameterValueError')
                return np.array([], dtype=object)


class Cmaps:

    @classmethod
    def retrieve_palette(cls, palette: Optional[str | Iterable[tuple | list]] = "tab_extended", categories: tuple | list = None) -> dict:
        """
        Retrieve a color palette based on the specified palette name or iterable of colors.

        Parameters
        ----------
        palette : Optional[str | Iterable[tuple | list]]
            The name of the palette or an iterable of colors.
        categories : Optional[tuple | list]
            The categories to map the colors to.

        Returns
        -------
        dict or palette
            A category-to-color mapping when categories are provided, otherwise the palette.
        """
        if isinstance(palette, str) and palette in Dyes.custom_cmaps:
            palette = getattr(Dyes, palette)
            if categories is None:
                return palette

        if isinstance(palette, tuple | list):
            if categories is None:
                return palette
            if len(palette) < len(categories):
                log(f"More categories ({len(categories)}) than colors ({len(palette)}). Generating additional colors randomly.", 
                    fmt="warning", class_='PaletteBuilderWarning')
                palette = (*palette, *random_color(len(categories) - len(palette)))
            return dict(zip(categories, palette))
        else:
            try:
                palette = mpl.colormaps[palette]
            except ValueError:
                palette = sns.color_palette(palette)
            except Exception as e:
                log(f"An error occurred while retrieving palette: <{palette}> -> {str(e)}. Defaulting to 'tab_extended' colormap.", 
                    fmt="warning", class_='PaletteBuilderWarning')
                palette = cls.retrieve_palette("tab_extended")

            if categories is None:
                return palette
            
            cat_count = len(categories)
            return {cat: mcolors.to_hex(palette(i / cat_count)) for i, cat in enumerate(categories)}

    @classmethod
    def retrieve_cmap(cls, cmap: str | mcolors.Colormap) -> mcolors.Colormap:
        """
        Retrieve a colormap based on the given name or Colormap object.

        Parameters
        ----------
        cmap : str | mcolors.Colormap
            The name of the colormap or a Colormap object.

        Returns
        -------
        mcolors.Colormap
            The corresponding Matplotlib colormap.
        """

        if isinstance(cmap, mcolors.Colormap):
            return cmap
        
        # Create a colormap from a qualitative palette if applicable
        if cmap in Dyes.qualitative_cmaps or cmap in Dyes.custom_cmaps:
            palette = cls.retrieve_palette(cmap)
            if isinstance(palette, mcolors.Colormap):
                return palette
            return mcolors.LinearSegmentedColormap.from_list(f'_{cmap}', palette)
        try:
            return mpl.colormaps[cmap]
        except Exception as e:
            log(f"Error retrieving colormap '{cmap}': {str(e)}. Available colormaps are: {', '.join(Dyes.cmaps)}",
                "Defaulting to 'iceshine' colormap.",
                fmt="error", class_='PainterError')
            return cls.retrieve_cmap('iceshine')


    @staticmethod
    def scale_cmap(data: pl.Series, *, min: float = None, max: float = None) -> Tuple[Any, Any]:
        """Build a Normalize + float64 value array from a polars Series."""
        try:
            vals = data.cast(pl.Float64, strict=False).to_numpy()

            if not isinstance(min, (int, float)):
                min = float(np.nanmin(vals)) if vals.size else 0.0
            if not isinstance(max, (int, float)):
                max = float(np.nanmax(vals)) if vals.size else 1.0

            if not (np.isfinite(max) or np.isfinite(min)):
                log("Invalid LUT range. Max and min values are not finite. Using default range (0.0, 1.0).", fmt="warning", class_='LUTWarning')
                if not np.isfinite(min):
                    min = 0.0
                if not np.isfinite(max):
                    max = 1.0

            if max <= min:
                log(f"Invalid LUT range. Max value must be greater than min value. Swapping values.", fmt="warning", class_='LUTWarning')
                min, max = max, min

            return plt.Normalize(min, max), vals

        except Exception as e:
            log(f"Error while computing LUT for {data.name or 'unknown data'}: {str(e)}", fmt="error", class_='LUTError')
            return plt.Normalize(0.0, 1.0), np.array([])

    @classmethod
    def showcase_cmaps(cls, *, which: str = "quantitative", **kwargs) -> plt.Figure:
        text_color = kwargs.get('text_color', 'black')

        if kwargs.get('cmaps') is None:
            match which:
                case "quantitative":
                    cmaps = Dyes.quantitative_cmaps
                case "qualitative":
                    cmaps = Dyes.qualitative_cmaps
                case _:
                    log(f"Unknown colormap type '{which}'. Supported types are 'quantitative' and 'qualitative'.", fmt="error", class_='InvalidParameterValueError')
        else:
            cmaps = kwargs.get('cmaps')

        n = len(cmaps)
        if n == 0:
            log("No colormaps provided for showcasing.", fmt="error", class_='InvalidParameterValueError')

        gradient = np.linspace(0, 1, 256)
        gradient = np.vstack((gradient, gradient))

        height = 0.35 + 0.15 + (n + (n - 1) * 0.1) * 0.22
        fig, axs = plt.subplots(nrows=n + 1, figsize=(6.4, height))
        fig.subplots_adjust(top=1 - 0.35 / height, bottom=0.15 / height, left=0.2, right=0.99)

        for ax, name in zip(axs, cmaps):
            ax.imshow(gradient, aspect='auto', cmap=cls.retrieve_cmap(name))
            ax.text(-0.02, 0.5, name[:-4] if name.endswith(' LUT') else name,
                    va='center', ha='right', fontsize=10, color=text_color,
                    fontfamily='monospace', transform=ax.transAxes)

        for ax in axs:
            ax.set_axis_off()
        fig.set_facecolor(kwargs.get('graph_backdrop', 'white'))
        return plt.gcf()




class Cbar:

    # Placement presets for the colorbar within the figure.
    PLACEMENTS = {
        'h-bottom':      {'x': 'left',   'y':  0.00,     'width': 'width',  'height':  0.04,     'ha': 'right',  'va': 'bottom',  'x_offset':  0.000,  'y_offset': 0.00,  'ticks_position': 'bottom'},
        'h-leftbottom':  {'x': 'left',   'y': 'bottom',  'width':  0.25,    'height':  0.08,     'ha': 'left',   'va': 'bottom',  'x_offset': -0.025,  'y_offset': 0.00,  'ticks_position': 'bottom'},
        'h-lefttop':     {'x': 'left',   'y': 'top',     'width':  0.25,    'height':  0.08,     'ha': 'left',   'va': 'top',     'x_offset': -0.025,  'y_offset': 0.00,  'ticks_position': 'bottom'},
        'h-top':         {'x': 'left',   'y': 'top',     'width': 'width',  'height':  0.04,     'ha': 'right',  'va': 'bottom',  'x_offset':  0.000,  'y_offset': 0.12,  'ticks_position': 'bottom'},
        'h-righttop':    {'x': 'right',  'y': 'top',     'width':  0.25,    'height':  0.08,     'ha': 'right',  'va': 'top',     'x_offset':  0.025,  'y_offset': 0.00,  'ticks_position': 'bottom'},
        'h-rightbottom': {'x': 'right',  'y': 'bottom',  'width':  0.25,    'height':  0.08,     'ha': 'right',  'va': 'bottom',  'x_offset':  0.025,  'y_offset': 0.00,  'ticks_position': 'bottom'},
        'v-right':       {'x': 'right',  'y': 'bottom',  'width':  0.03,    'height': 'height',  'ha': 'right',  'va': 'bottom',  'x_offset':  0.025,  'y_offset': 0.00,  'ticks_position': 'right'},
        'v-rightbottom': {'x': 'right',  'y': 'bottom',  'width':  0.06,    'height':  0.25,     'ha': 'right',  'va': 'bottom',  'x_offset':  0.025,  'y_offset': 0.00,  'ticks_position': 'right'},
        'v-righttop':    {'x': 'right',  'y': 'top',     'width':  0.06,    'height':  0.25,     'ha': 'right',  'va': 'top',     'x_offset':  0.025,  'y_offset': 0.00,  'ticks_position': 'right'},
        'v-left':        {'x': 'left',   'y': 'bottom',  'width':  0.03,    'height': 'height',  'ha': 'left',   'va': 'bottom',  'x_offset': -0.025,  'y_offset': 0.00,  'ticks_position': 'left'},
        'v-leftbottom':  {'x': 'left',   'y': 'bottom',  'width':  0.06,    'height':  0.25,     'ha': 'left',   'va': 'bottom',  'x_offset': -0.025,  'y_offset': 0.00,  'ticks_position': 'left'},
        'v-lefttop':     {'x': 'left',   'y': 'top',     'width':  0.06,    'height':  0.25,     'ha': 'left',   'va': 'top',     'x_offset': -0.025,  'y_offset': 0.00,  'ticks_position': 'left'}
    }

    # Default figure sizes (inches) for the standalone colorbar.
    STANDALONE_FIGSIZE = {'horizontal': (4, 1.5), 'vertical': (1.5, 4)}


    @property
    def placement_params(
        self, 
        placement: Literal['h-bottom', 'h-leftbottom','h-lefttop', 'h-top', 'h-righttop', 'h-rightbottom', 
                           'v-right', 'v-rightbottom', 'v-righttop', 'v-left', 'v-leftbottom', 'v-lefttop']
    ) -> dict:
        return self.PLACEMENTS[placement]


    def __init__(self, cmap, vmin, vmax, *, norm = None):
        """
        Initialize a colorbar.

        Attributes:
        -----------
        cmap : Colormap
            The colormap to use for the colorbar.
        vmin : float, optional
            Minimum data value for the colorbar.
        vmax : float, optional
            Maximum data value for the colorbar.
        """
        self.fig = None
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.norm = plt.Normalize(vmin=vmin, vmax=vmax) if norm is None else norm


    # TODO: review add_to_fig method:
    def add_to_fig(
        self, 
        fig, 
        placement: Literal['h-bottom', 'h-leftbottom','h-lefttop', 'h-top', 'h-righttop', 'h-rightbottom',
                           'v-right', 'v-rightbottom', 'v-righttop', 'v-left', 'v-leftbottom', 'v-lefttop'] | dict = 'v-right', 
        **kw
    ) -> plt.Figure:
        """ 
        Add the colorbar to an existing figure, reserving space with Matplotlib.

        Parameters:
        -----------
        fig : plt.Figure
            The figure to which the colorbar will be added.
        placement : str | dict, optional
            Placement of the colorbar relative to the figure. Can be a string key from `PLACEMENTS` or a custom dictionary defining the placement 
            `{orientation, x, y, width, height, ha, va, x_offset, y_offset, ticks_position}`.
        
            *Additional keyword arguments:*

        label : str, optional
            Label for the colorbar.
        fontsize : int, optional
            Font size for the colorbar labels and ticks.
        fontweight : str, optional
            Font weight for the colorbar labels.
        n_ticks : int, optional
            Number of ticks on the colorbar.
        ax : matplotlib.axes.Axes or iterable of Axes, optional
            Axes whose layout should make room for the colorbar. Defaults to the
            axes selected by ``ax_index`` (zero by default).

        Returns:
        --------
        plt.Figure
            The figure containing the added colorbar.
        """
        if fig is None:
            log("Figure must be provided when adding colorbar.", fmt="error", class_='ValueError')

        axes = kw.pop('ax', None)
        ax_index = kw.pop('ax_index', 0)
        if axes is None:
            figure_axes = [axis for axis in fig.axes if axis.get_gid() != 'pg:cbar']
            if not figure_axes:
                log("Figure must contain at least one axes for the colorbar.", fmt="error", class_='ValueError')
            axes = (figure_axes[ax_index],)
        elif isinstance(axes, plt.Axes):
            axes = (axes,)
        else:
            axes = tuple(axes)

        self.add_to_ax(*axes, placement=placement, **kw)
        plt.close(fig)
        return fig

    # TODO: review add_to_ax method, enable parsing overrides for placement and other kwargs:
    def add_to_ax(
        self, 
        *ax: plt.Axes, 
        placement: Literal['h-bottom', 'h-leftbottom','h-lefttop', 'h-top', 'h-righttop', 'h-rightbottom',
                           'v-right', 'v-rightbottom', 'v-righttop', 'v-left', 'v-leftbottom', 'v-lefttop'] | dict = 'v-right', 
        **kw
    ) -> plt.Axes:
        """
        Add the colorbar to one or more axes, reserving space through Matplotlib.

        The axes must belong to the same figure. The first axes is returned;
        the colorbar axes is available as ``self.cbar_ax``.
        """
        if not ax:
            log("At least one axes must be provided when adding a colorbar.", fmt="error", class_='ValueError')
        if any(not isinstance(axis, plt.Axes) for axis in ax):
            log("All arguments must be Matplotlib axes.", fmt="error", class_='ValueError')

        fig = ax[0].figure
        if any(axis.figure is not fig for axis in ax):
            log("All axes must belong to the same figure.", fmt="error", class_='ValueError')

        if isinstance(placement, str):
            try:
                self.o = 'vertical' if placement.startswith('v-') else 'horizontal'
                self.p = self.PLACEMENTS[placement]
            except KeyError:
                log(f"<placement> = '{placement}' not found in placements.", fmt="error", class_='KeyError')
        elif isinstance(placement, dict):
            self.o, self.p = self._assemble_placement(dict(placement))
        else:
            log(f"Invalid type for placement: {type(placement)}. Must be a string or a dictionary.", fmt="error", class_='ValueError')

        fig.canvas.draw()
        positions = [axis.get_position().bounds for axis in ax]
        left = min(position[0] for position in positions)
        bottom = min(position[1] for position in positions)
        right = max(position[0] + position[2] for position in positions)
        top = max(position[1] + position[3] for position in positions)
        bounds = (left, bottom, right - left, top - bottom)

        if self.o == 'vertical':
            location = self.p['x'] if self.p['x'] in ('left', 'right') else (
                'left' if self.p['ha'] == 'left' else 'right'
            )
            thickness = self._resolve(self.p['width'], bounds)
            fraction = thickness / bounds[2]
            length = self._resolve(self.p['height'], bounds)
            span = bounds[3]
            pad = abs(self._resolve(self.p['x_offset'], bounds)) / bounds[2]
        else:
            location = self.p['y'] if self.p['y'] in ('top', 'bottom') else (
                'top' if self.p['va'] == 'top' else 'bottom'
            )
            thickness = self._resolve(self.p['height'], bounds)
            fraction = thickness / bounds[3]
            length = self._resolve(self.p['width'], bounds)
            span = bounds[2]
            pad = abs(self._resolve(self.p['y_offset'], bounds)) / bounds[3]

        shrink = min(1.0, length / span)
        figure_width, figure_height = fig.get_size_inches()
        aspect = (
            length * figure_height / (thickness * figure_width)
            if self.o == 'vertical'
            else length * figure_width / (thickness * figure_height)
        )
        if self.o == 'vertical':
            align = 0.0 if self.p['va'] == 'bottom' else 1.0 if self.p['va'] == 'top' else 0.5
            anchor = (0.0, align)
            panchor = (0.0 if location == 'left' else 1.0, align)
        else:
            align = 0.0 if self.p['ha'] == 'left' else 1.0 if self.p['ha'] == 'right' else 0.5
            anchor = (align, 0.0 if location == 'bottom' else 1.0)
            panchor = anchor

        options = {
            'location': location,
            'fraction': fraction,
            'pad': pad,
            'shrink': shrink,
            'aspect': aspect,
            'anchor': anchor,
            'panchor': panchor,
        }
        for key in ('fraction', 'pad', 'shrink', 'aspect', 'anchor', 'panchor'):
            if key in kw:
                options[key] = kw[key]

        colorbar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=self.norm, cmap=self.cmap),
            ax=ax,
            **options,
        )
        n_ticks = kw.get('n_ticks', 5 if options['shrink'] > 0.5 else 3)
        self._style_cbar(colorbar, n_ticks, **kw)
        self._size_cbar_axes(colorbar, thickness, length)
        return ax[0]


    def get_standalone(self, figsize: tuple = None, *, cbar_sze: tuple = (6, 0.15), orientation: str = 'vertical', **kw) -> plt.Figure:
        """ 
        Draw the colorbar (standalone) on a new canvas. 
        
        Parameters:
        -----------
        figsize : tuple, optional
            Size of the figure. If not provided, defaults to `STANDALONE_FIGSIZE` based on orientation.
        cbar_sze : tuple, default (6, 0.15)
            Size of the colorbar (width, height). Default is (6, 0.15).
        orientation : str, default 'vertical'
            Orientation of the colorbar, either 'vertical' or 'horizontal'.

            *Additional keyword arguments:*

        label : str, optional
            Label for the colorbar.
        fontsize : int, optional
            Font size for the colorbar labels and ticks.
        fontweight : str, optional
            Font weight for the colorbar labels.
        n_ticks : int, optional
            Number of ticks on the colorbar.

        Returns:
        --------
        plt.Figure
            The figure containing the standalone colorbar.
        """
        self.p = None
        self.o = orientation
        fig = plt.figure(figsize=figsize or self.STANDALONE_FIGSIZE[orientation])
        ax_pos, n_ticks = self._standalone_cbar_ax_placement(*cbar_sze, **kw)
        self._place_cbar(fig, ax_pos, n_ticks, **kw)
        return fig


    def _place_cbar(self, fig, ax_pos, n_ticks, **kw):
        """Create the colorbar axes on `fig` at `ax_pos` and annotate it."""
        self.fig = fig
        self.cbar_ax = fig.add_axes(ax_pos)
        cbar = ColorbarBase(self.cbar_ax, cmap=self.cmap, norm=self.norm, orientation=self.o)
        self._style_cbar(cbar, n_ticks, **kw)
        return cbar


    def _style_cbar(self, cbar, n_ticks, **kw):
        """Apply the shared appearance and annotations to a colorbar."""
        self.fig = cbar.ax.figure
        self.cbar_ax = cbar.ax
        # Tagged on the axes: the gradient (QuadMesh) is rasterized into an <image> that loses its own gid.
        self.cbar_ax.set_gid('pg:cbar')
        # cbar.ax.spines['frame'].set_color(GP.get['frame_color'])
        for spine in cbar.ax.spines.values():
            spine.set_color(GP.get['frame_color'])
        self._annotate_cbar(cbar, n_ticks, **kw)
        return cbar


    def _size_cbar_axes(self, cbar, thickness, length):
        """Keep the colorbar axes at the normalized size requested by its preset."""
        cbar.ax.set_aspect('auto')

        def locate_cbar(ax, renderer):
            position = ax.get_position(original=True)
            if self.o == 'vertical':
                x = position.x0
                y = position.y1 - length if self.p['va'] == 'top' else position.y0
                if self.p['va'] not in ('top', 'bottom'):
                    y = position.y0 + (position.height - length) / 2
                return Bbox.from_bounds(x, y, thickness, length)

            y = position.y0
            x = position.x1 - length if self.p['ha'] == 'right' else position.x0
            if self.p['ha'] not in ('left', 'right'):
                x = position.x0 + (position.width - length) / 2
            return Bbox.from_bounds(x, y, length, thickness)

        cbar.ax.set_axes_locator(locate_cbar)
    

    def _annotate_cbar(self, cbar, n_ticks, **kw):
        ticks = np.linspace(float(self.vmin), float(self.vmax), n_ticks)

        if self.vmax >= 2.5:
            tick_labels = [f'{t:.0f}' for t in ticks]
        else:
            tick_labels = [f'{t:.2f}' for t in ticks]

        axis = cbar.ax.xaxis if self.o == 'horizontal' else cbar.ax.yaxis
        if self.p:
            position = self.p['ticks_position']
        else:
            position = kw.get('ticks_position', 'right' if self.o == 'vertical' else 'bottom')

        axis.set_label_text(
            kw.get('label', ''), 
            fontsize=kw.get('fontsize', 10),
            color=GP.get['text_color'],
        ).set_gid('pg:cbar-label')
        axis.set_label_position(position)
        axis.set_ticks(ticks)
        axis.set_ticks_position(position)
        axis.set_tick_params(
            length=GP.get['tick_length'],
            colors=GP.get['tick_color']
        )
        axis.set_ticklabels(tick_labels, fontsize=kw.get('fontsize', 9), color=GP.get['frame_color'])


    def get_cbar_ax_placement(self, fig, **kw) -> tuple[list, int]:
        """
        Position for the colorbar axes relative to an existing axes in `fig` for the given orientation `o`.

        Returns:
            tuple: ([left, bottom, width, height], suggested number of ticks)
        """
        bounds = fig.get_axes()[kw.get('ax_index', 0)].get_position().bounds

        x, y = self._resolve(self.p['x'], bounds), self._resolve(self.p['y'], bounds)
        width, height = self._resolve(self.p['width'], bounds), self._resolve(self.p['height'], bounds)
        x_offset, y_offset = self._resolve(self.p['x_offset'], bounds), self._resolve(self.p['y_offset'], bounds)

        if self.p['ha'] == 'left':
            x -= width
        if self.p['va'] == 'top':
            y -= height

        ax_pos = [float(x + x_offset), float(y + y_offset), float(width), float(height)]

        is_long = (width > bounds[2] / 2) if self.o == 'horizontal' \
            else (height > bounds[3] / 2)
        return ax_pos, kw.get('n_ticks', 5 if is_long else 3)


    def _standalone_cbar_ax_placement(self, width, height, **kw) -> tuple[list, int]:
        ticks_far_side = kw.get('ticks_position', 'bottom') in ('bottom', 'left')
        cross = 1 - height if ticks_far_side else 0
        along, length = 0, 1

        if self.o == 'horizontal':
            return [along, cross, length, height], kw.get('n_ticks', 5)
        return [cross, along, width, length], kw.get('n_ticks', 5)


    def _resolve(self, item, bounds) -> float:
        """ Resolve the placement (key) and get a numeric value for the figure bounds. """

        if not isinstance(item, str):
            return float(item)
        
        # Maps preset keywords to either:
        #  an index used for accessing the figure bounds (left, bottom, width, height) 
        #  or to a function for computing the (right, top) ax alignment values from the bounds.
        ref = {
            'left': 0,
            'bottom': 1,
            'right': lambda b: b[0] + b[2],
            'top': lambda b: b[1] + b[3],
            'width': 2,
            'height': 3
        }[item]

        return float(ref(bounds) if callable(ref) else bounds[ref])

    
    def _assemble_placement(self, p) -> tuple[str, dict]:
        """ Guard for when a dictionary is parsed as a placement. """
        o = p.get('orientation', 'vertical')
        fallback = self.PLACEMENTS['v-right'] if o == 'vertical' else self.PLACEMENTS['h-bottom']
        p['x'] = p.get('x', fallback['x'])
        p['y'] = p.get('y', fallback['y'])
        p['ha'] = p.get('ha', fallback['ha'])
        p['va'] = p.get('va', fallback['va'])
        p['width'] = p.get('width', fallback['width'])
        p['height'] = p.get('height', fallback['height'])
        p['x_offset'] = p.get('x_offset', fallback['x_offset'])
        p['y_offset'] = p.get('y_offset', fallback['y_offset'])
        p['ticks_position'] = p.get('ticks_position', fallback['ticks_position'])

        return o, p




class Painter:

    @classmethod
    def paint(
        cls,
        data: pl.DataFrame,
        *,
        color_by: Optional[str | tuple[str, Literal['categorical', 'numeric']] | list[str]] = None,
        color: Any = 'default',
        **kw
    ):
        """
        Assign colors to the data based on the provided parameters and return format.

        Parameters
        ----------
        data : pl.DataFrame
            The data to be colored.
        color : Any, optional
            A color or a color map.
        color_by : Optional[str | tuple[str, Literal['categorical', 'numeric']]], optional
            The column or specification to color by. Default is None.

            *Additional keyword arguments:*

        get_dtype : bool, default False
            Whether to return the data type of the color_by column.
        get_params : bool, default False
            Whether to return a dict with the parameters used for coloring.
        get_cbar : bool, default False
            Whether to return the colorbar associated with the coloring (will be returned if `color_by`'s dtype is 'numeric').

        Returns
        -------
        dict or list
        """
        data = ensure_polars(data)

        if color_by is not None:
            return cls._color_by(data, color_by, color, **kw)
        elif color in ('random', 'random greys'):
            return cls._color(data, color, **kw)
        
        if color == 'default':
            color = '#235eb0'
        if (color in list(mcolors.CSS4_COLORS.keys()) or 
              color in list(mcolors.BASE_COLORS.keys()) or
              color in list(mcolors.TABLEAU_COLORS.keys()) or
              color in list(mcolors.XKCD_COLORS.keys()) or
              is_color_code(color)):
            return color
        else:
            log(f"Invalid color parameter: {color}. Must be either a valid color name, hex code, or one of ['random', 'random greys'].", 
                fmt="error", class_='InvalidParameterValueError')
            

    @classmethod
    def _color_by(
        cls, 
        data: pl.DataFrame,
        color_by: str | tuple[str, Literal['categorical', 'numeric']] | list[str],
        color: Any = 'default',
        **kw
    ) -> np.ndarray | tuple:

        datatype = None
        if isinstance(color_by, tuple) and len(color_by) == 2:
            color_by, datatype = color_by
            if datatype not in ('categorical', 'numeric'):
                log(f"Invalid datatype parameter '{datatype}' for color_by. Must be one of ['categorical', 'numeric'].", fmt="error", class_='InvalidParameterValueError')

        if isinstance(color_by, list):
            datatype = 'categorical'
            if any(col not in data.columns for col in color_by):
                log(f"Some of the columns specified in <color_by> are not found in the DataFrame.", fmt="error", class_='InvalidParameterValueError')
        else:
            if color_by not in data.columns:
                log(f"<color_by> column: '{color_by}' not found in the DataFrame.", fmt="error", class_='InvalidParameterValueError')

            dtype = data.schema[color_by]

        get_dtype = kw.get('get_dtype', False)
        if datatype == 'categorical' or dtype in (pl.Categorical, pl.Enum, pl.Utf8, pl.Boolean):
            if get_dtype:
                return 'categorical', cls._categorical_colors(data, color_by, color, **kw)
            return cls._categorical_colors(data, color_by, color, **kw)
        elif datatype == 'numeric' or dtype.is_numeric():
            if get_dtype:
                return 'numeric', cls._numeric_colors(data, color_by, color, **kw)
            return cls._numeric_colors(data, color_by, color, **kw)
        else:
            log(f"Invalid color_by value: '{color_by}'. Must be a column name in",
                "spot_data with categorical or numeric data or a tuple where the",
                "data type is specified (column_name, 'categorical'|'numeric').",
                fmt='error', class_='InvalidParameterValueError')


    @classmethod
    def _color(
        cls,
        data: pl.DataFrame,
        color: Literal['random', 'random greys'] = 'random',
        **kw
    ) -> np.ndarray:
        
        n = kw.get('n', max(data.height, 1))
        if color == 'random':
            return random_color(n)
        else:
            return random_grey(n)


    @classmethod
    def _categorical_colors(
            cls, 
            data: pl.DataFrame, 
            color_by: str | list, 
            color: str | list | dict = 'default',
            **kw
        ) -> Any:

        color = 'tab_extended' if color == 'default' else color

        if isinstance(color_by, list):
            categories = pl.concat([data[[c for c in color_by]]], how='horizontal')
            categories = list(
                pl.Series(
                    [
                        None if any(v is None for v in row) else '.'.join(str(v) for v in row)
                        for row in categories.to_numpy()
                    ]
                ).drop_nulls().unique(maintain_order=True)
            )
        else:
            categories = data[color_by].drop_nulls().unique(maintain_order=True).to_list()

        if isinstance(color, str):
            if color not in Dyes.cmaps:
                log(f"Colormap '{color}' was not recognized. Defaulting to the 'tab_extended' colormap. "
                    "To paint categorical variables, choose from the selected colormaps, including qualitative: "
                    f"{', '.join(Dyes.qualitative_cmaps)}, or quantitative: {', '.join(Dyes.quantitative_cmaps)}",
                    fmt="warning", class_='PainterWarning')
                color = 'tab_extended'
            mapped_colors = retrieve_palette(color, categories)
        elif isinstance(color, list):
            mapped_colors = retrieve_palette(color, categories)
        elif isinstance(color, dict):
            mapped_colors = color
        else:
            log(f"Invalid color type: {type(color)}. Must be str, list, or dict.", fmt="error", class_='PainterError')

        # Vectorized value -> color mapping; unmapped/null values fall back to black.
        match kw.get('return_', 'dict'):
            case 'dict':
                return mapped_colors
            case 'array':
                categories = pl.Series(categories)
                return categories.cast(pl.Utf8).replace_strict(
                    {str(k): v for k, v in mapped_colors.items()},
                    default="#000000FF",
                ).to_numpy()
            case _:
                log(f"Invalid <return_> argument: {kw.get('return_', 'dict')}. Must be 'dict' or 'array'.", fmt="error", class_='PainterError')


    @classmethod
    def _numeric_colors(
            cls, 
            data: pl.DataFrame, 
            color_by: str,
            color: str = 'default',
            **kw
        ) -> np.ndarray | dict:

        color = 'iceshine' if color == 'default' else color

        if color not in Dyes.quantitative_cmaps:
            log(f"Colormap '{color}' is not a recognized quantitative colormap. "
                f"Defaulting to 'iceshine'. Supported colormaps include: {', '.join(Dyes.quantitative_cmaps)}.", 
                fmt="warning", class_='PainterWarning')
            color = 'peregrin_qn'
        cmap = retrieve_cmap(color)

        vmin = kw.get('vmin', None)
        vmax = kw.get('vmax', None)
        if vmin is None:
            vmin = data[color_by].min() 
        if vmax is None:
            vmax = data[color_by].max()

        norm, vals = Cmaps.scale_cmap(
            data[color_by],
            min=vmin,
            max=vmax,
        )

        try:
            out = {'colors': cmap(norm(vals))}

            # RGBA (N,4) float array — far cheaper downstream than an object column.
            if kw.get('get_params', False):
                out.update({
                    'cmap': color,
                    'norm': norm,
                    'vals': vals
                })
            # Include a colorbar instance if requested.
            if kw.get('get_cbar', False):
                cbar = Cbar(retrieve_cmap(color), vmin = vmin, vmax = vmax, norm = norm)
                out['cbar'] = cbar

            return out if len(out) > 1 else out['colors']
        
        except Exception as e:
            log(f"Error applying quantitative colormap: '{color}' to data: {e}", fmt="error", class_='PainterError')


retrieve_palette = Cmaps.retrieve_palette
retrieve_cmap = Cmaps.retrieve_cmap
scale_cmap = Cmaps.scale_cmap

color_generator = ColorGenerator()
random_color = color_generator.random_color
random_grey = color_generator.random_grey

paint = Painter().paint

__all__ = [name for name in globals() if not name.startswith('_')]