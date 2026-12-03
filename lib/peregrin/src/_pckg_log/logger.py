from __future__ import annotations
import inspect
import json
from warnings import warn
import time
from pathlib import Path
from typing import Literal, Optional
# from dataclasses import classmethod

from ._pckg_exceptions import PeregrinError, PeregrinWarning
from ..utils import get_aliases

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
    BGBLACK   = '\033[40m'
    BGGREY    = '\033[100m'
    BGWHITE   = '\033[47m'
    BGMAGENTA = '\033[45m'
    BGBLUE    = '\033[44m'
    BGCYAN    = '\033[46m'
    BGGREEN   = '\033[42m'
    BGYELLOW  = '\033[43m'
    BGRED     = '\033[41m'

    def __self__(): pass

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
        'warning': (formats['bold'], formats['yellow']),
        'error':   (formats['bold'], formats['red']),
        'none':     formats['white']
    })


    def fprint(self, text: str, *styles: object) -> str:
        for style in styles:
            if style not in self.formats:
                raise ValueError(f'Unknown style: {style}')
            if isinstance(self.formats[style], tuple):
                for s in self.formats[style]:
                    text = s(self, text)
            else:
                text = self.formats[style](self, text)
        return text


    def __call__(
        self,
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

        Attributes
        ----------
        mode : str, default 'print'
            The default mode of logging (`'print'`, `'cache'` or `'raise'`).
        source : bool, default True
            Indicates whether to include the source of the log message in the printed output.
        """
        kw = get_aliases(kw, self.ALIASES)

        mode = kw.get('mode', self.mode)
        source = kw.get('source', self.source)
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
        
        msg_text  = kw.get('sep', ' ').join(map(str, msg))
        msg_src   = f"{call_source}:{call_line}"

        fmt = (fmt,) if isinstance(fmt, str) else fmt
        fmt_timestamp = self.fprint(timestamp, *fmt)

        if not kw.get('timestamp', True):
            fmt_timestamp = ' ' * 8
        
        fmt_msg_text  = self.fprint(msg_prfx + msg_text, *fmt)
        fmt_msg_src   = self.fprint(msg_src, 'italic')

        if isinstance(class_, str):
            class_ = globals().get(class_, None)

        fmt_message = f'{fmt_timestamp}   {fmt_msg_text}'

        if mode != 'cache':
            if mode == 'raise':
                if mode == 'raise' and fmt == 'error':
                    if class_ is None:
                        class_ = PeregrinError
                    raise class_(f'{fmt_message} {fmt_msg_src}')
                elif mode == 'raise' and fmt == 'warning':
                    if class_ is None:
                        class_ = PeregrinWarning
                    warn(f'{fmt_message} {fmt_msg_src}', class_, stacklevel=stacklevel)
                    return
            if source:
                fmt_message += '\n' + 11 * ' ' + f'{fmt_msg_src}'
            print(fmt_message)
            return

        message = {
            'timestamp': timestamp,
            'format': fmt,
            'message': msg_text,
            'source': call_source,
            'line': call_line,
            'class': class_.__name__ if class_ else None,
        }

        log = self.LOG_FILE.read_text(encoding='utf-8').strip() if self.LOG_FILE.exists() else None
        entries = json.loads(log) if log else []
        if not isinstance(entries, list):
            raise ValueError(f'{self.LOG_FILE} must contain a JSON array')
        entries.insert(0, message)
        if len(entries) > 100:
            entries = entries[:100]
        with self.LOG_FILE.open('w', encoding='utf-8') as file:
            json.dump(entries, file, ensure_ascii=False, indent=2, default=str)
            file.write('\n')


    def clear_log(self) -> None:
        if self.LOG_FILE.exists():
            self.LOG_FILE.write_text('[]', encoding='utf-8')
        else:
            self.LOG_FILE.touch(exist_ok=True)

log = Logger()