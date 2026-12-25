from __future__ import annotations

import builtins
import inspect
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Literal, Optional
from warnings import warn

from .exceptions import PeregrinError, PeregrinWarning
from ..utils import map_aliases


class Logger:

    ALIASES = {
        'fmt': ['lvl', 'level', 'format', 'style', 'type']
    }

    mode = 'print'
    source = True

    LOG_FILE = Path(__file__).with_name('log.json')

    # Source - https://stackoverflow.com/a/287944
    # Posted by joeld, modified by community. See post 'Timeline' for change history
    # Retrieved 2026-11-15, License - CC BY-SA 4.0
    BLACK     = '\033[30m'
    GREY      = '\033[90m'
    MAGENTA   = '\033[95m'
    BLUE      = '\033[94m'
    DIMBLUE   = '\033[34m'
    CYAN      = '\033[96m'
    GREEN     = '\033[92m'
    DIMGREEN  = '\033[32m'
    YELLOW    = '\033[93m'
    DIMYELLOW = '\033[33m'
    RED       = '\033[91m'
    DIMRED    = '\033[31m'
    ITALIC    = '\033[3m'
    BOLD      = '\033[1m'
    ENDC      = '\033[0m'
    UNDERLINE = '\033[4m'
    STRIKETHR = '\033[9m'
    BLINKING  = '\033[5m'
    BGBLACK   = '\033[40m'
    BGGREY    = '\033[100m'
    BGWHITE   = '\033[47m'
    BGMAGENTA = '\033[45m'
    BGBLUE    = '\033[44m'
    BGCYAN    = '\033[46m'
    BGGREEN   = '\033[42m'
    BGYELLOW  = '\033[43m'
    BGRED     = '\033[41m'

    formats = {
        'black': lambda self, text: f'{self.BLACK}{text}{self.ENDC}',
        'grey': lambda self, text: f'{self.GREY}{text}{self.ENDC}',
        'white': lambda _, text: text,
        'magenta': lambda self, text: f'{self.MAGENTA}{text}{self.ENDC}',
        'blue': lambda self, text: f'{self.BLUE}{text}{self.ENDC}',
        'dimblue': lambda self, text: f'{self.DIMBLUE}{text}{self.ENDC}',
        'cyan': lambda self, text: f'{self.CYAN}{text}{self.ENDC}',
        'green': lambda self, text: f'{self.GREEN}{text}{self.ENDC}',
        'dimgreen': lambda self, text: f'{self.DIMGREEN}{text}{self.ENDC}',
        'yellow': lambda self, text: f'{self.YELLOW}{text}{self.ENDC}',
        'dimyellow': lambda self, text: f'{self.DIMYELLOW}{text}{self.ENDC}',
        'red': lambda self, text: f'{self.RED}{text}{self.ENDC}',
        'dimred': lambda self, text: f'{self.DIMRED}{text}{self.ENDC}',
        'bold': lambda self, text: f'{self.BOLD}{text}{self.ENDC}',
        'italic': lambda self, text: f'{self.ITALIC}{text}{self.ENDC}',
        'underline': lambda self, text: f'{self.UNDERLINE}{text}{self.ENDC}',
        'strikethrough': lambda self, text: f'{self.STRIKETHR}{text}{self.ENDC}',
        'blinking': lambda self, text: f'{self.BLINKING}{text}{self.ENDC}',
        'bgblack': lambda self, text: f'{self.BGBLACK}{text}{self.ENDC}',
        'bggrey': lambda self, text: f'{self.BGGREY}{text}{self.ENDC}',
        'bgwhite': lambda self, text: f'{self.BGWHITE}{text}{self.ENDC}',
        'bgmagenta': lambda self, text: f'{self.BGMAGENTA}{text}{self.ENDC}',
        'bgblue': lambda self, text: f'{self.BGBLUE}{text}{self.ENDC}',
        'bgcyan': lambda self, text: f'{self.BGCYAN}{text}{self.ENDC}',
        'bggreen': lambda self, text: f'{self.BGGREEN}{text}{self.ENDC}',
        'bgyellow': lambda self, text: f'{self.BGYELLOW}{text}{self.ENDC}',
        'bgred': lambda self, text: f'{self.BGRED}{text}{self.ENDC}',
    }
    formats.update({
        'debug':    formats['grey'],
        'info':     formats['white'],
        'success':  formats['green'],
        'warning': (formats['bold'], formats['dimyellow']),
        'error':   (formats['bold'], formats['red']),
        'none':     formats['white'],
    })

    # State used to collapse identical consecutive messages into one (x2, x3, ...)
    _last_mkey = None
    _multiplicate_count = 0
    _last_lines = 0  # physical terminal lines taken by the last printed message
    _ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')

    @classmethod
    def fprint(cls, text: str, *styles: object) -> str:
        for style in styles:
            if style not in cls.formats:
                cls.log(f'Unknown style: {style}', class_='ValueError')
            if isinstance(cls.formats[style], tuple):
                for s in cls.formats[style]:
                    text = s(cls, text)
            else:
                text = cls.formats[style](cls, text)
        return text

    @classmethod
    def _count_lines(cls, text: str) -> int:
        """Number of physical terminal lines `text` occupies (ignores ANSI codes, accounts for wrapping)."""
        cols = shutil.get_terminal_size((80, 24)).columns
        total = 0
        for line in text.split('\n'):
            visible = len(cls._ANSI_RE.sub('', line))
            total += max(1, -(-visible // cols))  # ceil division
        return total

    @classmethod
    def log(
        cls,
        *msg: object,
        class_: Optional[object | str] = None,
        fmt: Optional[str] = None,
        **kw,
    ) -> None:
        """
        Log messages with optional formatting.

        Parameters
        ----------
        *msg : object
            The message(s) to log.
        class_ : Optional[object | str], default None
            The class specifying the warning or error type. If **class_** is specified, while **fmt** is `None`, **fmt** will be inferred from the **class_**.
        fmt : Optional[str], default None
            The format of the message (e.g., `'debug'`, `'info'`, `'success'`, `'warning'`, `'error'`, or simpler 
            such as `'magenta'`, `'cyan'`, `'bold'`, `'italic'`, `'underline'`, `'bggrey'`, `'bgyellow'`, etc.).
            See the `Logger.formats` dictionary for all available styles.
        
            *Additional keyword arguments:*

        sep : str, default ' '
            Separator used to join multiple message parts.
        mode : Literal['print', 'cache', 'raise'], default log.mode ('print'),
            Overrides the instance's mode of logging for a specific call.
        source : bool, default log.source (True),
            Overrides the instance's source setting for this specific call.
        stacklevel : int, default 2
            The stack level to use when reporting the source of the log message.
        timestamp : bool, default True
            Whether to show the timestamp.
        overwrite : bool, default True
            Whether identical consecutive messages are collapsed. Interactive
            terminals rewrite the previous entry and show an `xN` counter.

        Attributes
        ----------
        mode : str, default 'print'
            The default mode of logging (`'print'`, `'cache'` or `'raise'`).
        source : bool, default True
            Indicates whether to include the source of the log message in the printed output.
        """
        kw = map_aliases(kw, cls.ALIASES)

        mode = kw.get('mode', cls.mode)
        source = kw.get('source', cls.source)
        stacklevel = kw.get('stacklevel', 2)

        frame = inspect.currentframe().f_back
        call_source = frame.f_code.co_filename
        call_line = frame.f_lineno
        local_t = time.localtime()

        class_name = class_
        if isinstance(class_, type):
            class_name = class_.__name__

        if fmt is None and class_ is not None:
            if class_name.lower().endswith('warning'):
                fmt = 'warning'
            elif class_name.lower().endswith('error'):
                fmt = 'error'
            else:
                fmt = 'none'

        timestamp = f'{local_t.tm_hour:02}:{local_t.tm_min:02}:{local_t.tm_sec:02}'

        match fmt:
            case 'debug':
                msg_prfx = f'[{fmt}] '
            case 'success':
                msg_prfx = '\u2714 '
            case 'warning':
                class_name = 'PeregrinWarning' if class_ is None else class_name
                msg_prfx = f'{class_name}: '
            case 'error':
                class_name = 'PeregrinError' if class_ is None else class_name
                msg_prfx = f'{class_name}: '
            case None:
                fmt = 'none'
                msg_prfx = ''
            case _:
                msg_prfx = ''

        msg_text = kw.get('sep', ' ').join(map(str, msg))
        msg_src = f'{call_source}:{call_line}'

        styles = (fmt,) if isinstance(fmt, str) else tuple(fmt)
        fmt_timestamp = cls.fprint(timestamp, *styles)

        if not kw.get('timestamp', True):
            fmt_timestamp = ' ' * 8

        fmt_msg_text = cls.fprint(msg_prfx + msg_text, *styles)
        fmt_msg_src = cls.fprint(msg_src, 'italic')

        if isinstance(class_, str):
            class_ = globals().get(class_) or getattr(builtins, class_, None)

        fmt_message = f'{fmt_timestamp}   {fmt_msg_text}'

        if mode != 'cache':
            if mode == 'raise':
                if 'error' in styles:
                    raise (class_ or PeregrinError)(f'{fmt_message} {fmt_msg_src}')
                if 'warning' in styles:
                    warn(f'{fmt_message} {fmt_msg_src}', class_ or PeregrinWarning, stacklevel=stacklevel)
                    return

            # Collapse identical consecutive messages. The key ignores the timestamp,
            # so repeats collapse no matter when they happen.
            # message_key = (styles, msg_prfx + msg_text, msg_src)
            message_key = fmt_message
            same_message = bool(kw.get('overwrite', True) and cls._last_mkey == message_key)
            interactive = sys.stdout.isatty()
            repeated = same_message and interactive

            if same_message and not interactive:
                cls._last_lines = 0
                return

            if repeated:
                cls._multiplicate_count += 1
                fmt_message += cls.fprint(f' [x{cls._multiplicate_count}]', 'italic', *styles)
            else:
                cls._multiplicate_count = 0
            cls._last_mkey = message_key

            if source:
                fmt_message += '\n' + 11 * ' ' + fmt_msg_src

            # On a repeat, jump back to the first line of the previous message
            # and clear everything below it before re-printing.
            erase = f'\x1b[{cls._last_lines}F\x1b[J' if repeated and cls._last_lines else ''

            print(erase + fmt_message)
            cls._last_lines = cls._count_lines(fmt_message)
            return

        message = {
            'timestamp': timestamp,
            'format': fmt,
            'message': msg_text,
            'source': call_source,
            'line': call_line,
            'class': class_.__name__ if class_ else None,
        }

        entries = cls._read_entries()
        entries.insert(0, message)
        entries = entries[:100]
        with cls.LOG_FILE.open('w', encoding='utf-8') as file:
            json.dump(entries, file, ensure_ascii=False, indent=2, default=str)
            file.write('\n')

    @classmethod
    def _read_entries(cls) -> list[dict]:
        """Read the JSON log file, returning an empty list if it doesn't exist or is empty."""
        raw = cls.LOG_FILE.read_text(encoding='utf-8').strip() if cls.LOG_FILE.exists() else ''
        entries = json.loads(raw) if raw else []
        if not isinstance(entries, list):
            raise ValueError(f'{cls.LOG_FILE} must contain a JSON array')
        return entries

    @classmethod
    def get_log(cls, how: Literal['all', 'last'] = 'all') -> list[dict] | dict | None:
        entries = cls._read_entries()

        if how == 'last':
            return entries[0] if entries else None

        return entries

    @classmethod
    def clear_log(cls) -> None:
        if cls.LOG_FILE.exists():
            cls.LOG_FILE.write_text('[]', encoding='utf-8')
        else:
            cls.LOG_FILE.touch(exist_ok=True)

    @property
    def get_log_file_path(self) -> Path:
        return self.LOG_FILE


logger = Logger()
log = logger.log