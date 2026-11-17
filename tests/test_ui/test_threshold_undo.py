# Copyright (c) 2024-2026 pilgrim_tabby

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Tests for the shared undo list and undoing a threshold Set."""

from pathlib import Path

from splitter.threshold_helper import ThresholdState, apply_threshold
from ui import threshold_undo
from ui.undo_history import UndoStack


class _Split:
    def __init__(self, path: Path) -> None:
        self._path = str(path)
        self.name = path.stem
        self.stripped_name = "003_splendido"
        self.threshold = 0.9
        self.threshold_is_default = True


class _Ctrl:
    def __init__(self, splits) -> None:
        self._undo_history = UndoStack()
        self._main_window = None
        self._splitter = type("S", (), {})()
        self._splitter.splits = type("D", (), {})()
        self._splitter.splits.list = splits
        self._splitter.result_text = None


def test_undo_takes_back_whatever_was_done_last():
    done = []
    stack = UndoStack()
    stack.push("crop", lambda: done.append("undo crop"), lambda: done.append("redo crop"))
    stack.push("threshold", lambda: done.append("undo set"), lambda: done.append("redo set"))
    stack.undo()
    stack.undo()
    stack.redo()
    assert done == ["undo set", "undo crop", "redo crop"]


def test_new_action_after_undo_clears_redo():
    done = []
    stack = UndoStack()
    stack.push("a", lambda: done.append("undo a"), lambda: done.append("redo a"))
    stack.undo()
    stack.push("b", lambda: None, lambda: None)
    stack.redo()
    assert done == ["undo a"]


def test_dropping_crop_keeps_threshold_entries():
    done = []
    stack = UndoStack()
    stack.push("threshold", lambda: done.append("undo set"), lambda: None)
    stack.push("crop", lambda: done.append("undo crop"), lambda: None)
    stack.drop("crop")
    stack.undo()
    assert done == ["undo set"]


def test_undo_and_redo_a_set_threshold(tmp_path):
    image = tmp_path / "003_splendido_@42@_[15].png"
    image.write_bytes(b"png")
    split = _Split(image)
    ctrl = _Ctrl([split])

    before = ThresholdState(split)
    apply_threshold(split, 86.4)
    threshold_undo.record_threshold_change(ctrl, split, before)
    assert (tmp_path / "003_splendido_@42@_[15]_(86.4).png").is_file()

    ctrl._undo_history.undo()
    assert image.is_file() and split._path == str(image)
    assert split.threshold == 0.9 and split.threshold_is_default
    assert "back to default" in ctrl._splitter.result_text

    ctrl._undo_history.redo()
    assert Path(split._path).name == "003_splendido_@42@_[15]_(86.4).png"
    assert abs(split.threshold - 0.864) < 1e-9 and not split.threshold_is_default


def test_undo_reaches_the_reloaded_split(tmp_path):
    # Mask tool: the helper set the threshold on its own object, then the
    # splits reloaded and a different object holds the file
    image = tmp_path / "003_splendido_(80).png"
    image.write_bytes(b"png")
    helper_split = _Split(image)
    helper_split.threshold, helper_split.threshold_is_default = 0.8, False
    before = ThresholdState(helper_split)
    apply_threshold(helper_split, 86.4)
    reloaded = _Split(Path(helper_split._path))
    reloaded.threshold, reloaded.threshold_is_default = 0.864, False
    ctrl = _Ctrl([reloaded])
    threshold_undo.record_threshold_change(ctrl, helper_split, before)

    ctrl._undo_history.undo()
    assert image.is_file()
    assert reloaded._path == str(image) and reloaded.threshold == 0.8


def test_pickers_reopen_in_the_last_folder(tmp_path, monkeypatch):
    import settings
    from ui import recent_folders

    stored = {}
    monkeypatch.setattr(settings, "get_str", lambda key: str(stored.get(key)))
    monkeypatch.setattr(settings, "set_value", lambda key, value: stored.__setitem__(key, value))
    burst = tmp_path / "Burst shots 2026-11-17"
    burst.mkdir()

    assert recent_folders.start_dir(recent_folders.FRAME, "base") == "base"
    recent_folders.remember(recent_folders.FRAME, str(burst / "0042.png"))
    assert recent_folders.start_dir(recent_folders.FRAME, "base") == str(burst)
    burst.rmdir()  # folder gone: back to the fallback
    assert recent_folders.start_dir(recent_folders.FRAME, "base") == "base"
