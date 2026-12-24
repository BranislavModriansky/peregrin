from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

package_root = Path(__file__).resolve().parents[1] / "lib" / "peregrin"
sys.path.insert(0, str(package_root))

from src.messages.logging import Logger


def _emit_duplicate_message():
    Logger.log("duplicate warning", fmt="warning", timestamp=False, source=False)


def test_identical_messages_are_suppressed_on_noninteractive_output(capsys, monkeypatch):
    monkeypatch.setattr(Logger, "_last_mkey", None)
    monkeypatch.setattr(Logger, "_last_lines", 0)
    monkeypatch.setattr(Logger, "_multiplicate_count", 0)

    _emit_duplicate_message()
    _emit_duplicate_message()

    output = capsys.readouterr().out
    assert output.count("duplicate warning") == 1


def test_identical_messages_rewrite_on_interactive_output(capsys, monkeypatch):
    monkeypatch.setattr(Logger, "_last_mkey", None)
    monkeypatch.setattr(Logger, "_last_lines", 0)
    monkeypatch.setattr(Logger, "_multiplicate_count", 0)
    monkeypatch.setattr(Logger, "_last_display_handle", None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    _emit_duplicate_message()
    _emit_duplicate_message()

    output = capsys.readouterr().out
    assert "\x1b[1F\x1b[J" in output
    assert "[x1]" in output


def test_identical_messages_update_notebook_display_with_counter(capsys, monkeypatch):
    class FakeDisplayHandle:
        def __init__(self, text):
            self.text = text

        def update(self, text):
            self.text = text

    handles = []
    ipython = ModuleType("IPython")
    ipython.__path__ = []
    ipython.get_ipython = lambda: SimpleNamespace(kernel=object())
    display_module = ModuleType("IPython.display")

    def display(text, display_id=False):
        assert display_id is True
        handle = FakeDisplayHandle(text)
        handles.append(handle)
        return handle

    display_module.display = display
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    monkeypatch.setattr(Logger, "_last_mkey", None)
    monkeypatch.setattr(Logger, "_last_lines", 0)
    monkeypatch.setattr(Logger, "_multiplicate_count", 0)
    monkeypatch.setattr(Logger, "_last_display_handle", None)

    _emit_duplicate_message()
    _emit_duplicate_message()

    assert capsys.readouterr().out == ""
    assert len(handles) == 1
    assert "[x1]" in handles[0].text
