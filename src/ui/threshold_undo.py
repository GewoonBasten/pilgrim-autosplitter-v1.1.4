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
"""Cmd/Ctrl+Z for thresholds set from the threshold helper or missed split window.

Undo renames the split image back to its old name and puts the old threshold
back in the loaded split; redo sets it again. Works on the file, so it still
applies after the splits were reloaded (e.g. after the mask tool).
"""

import os
from pathlib import Path

from splitter.threshold_helper import ThresholdState, format_percent, use_file
from ui.window_chrome import message_warning


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _switch(ctrl, split, frm: ThresholdState, to: ThresholdState, done: str) -> None:
    """Move the split image file from ``frm`` to ``to`` and update the splits."""
    if not frm.path.is_file():
        message_warning(
            ctrl._main_window,
            "Undo",
            "That split image isn't where it was anymore.",
            str(frm.path),
        )
        return
    # The split given, plus the loaded split for this file if the splits
    # were reloaded since (they're different objects then)
    loaded = [s for s in ctrl._splitter.splits.list if _same(Path(s._path), frm.path)]
    targets = loaded + ([split] if all(s is not split for s in loaded) else [])
    try:
        if not _same(frm.path, to.path):
            if to.path.exists():
                raise FileExistsError(f"A file named {to.path.name} already exists.")
            frm.path.rename(to.path)
    except OSError as exc:
        message_warning(ctrl._main_window, "Undo", "Couldn't change the threshold.", str(exc))
        return
    for target in targets:
        use_file(target, to.path, to.threshold, to.is_default)
    value = "default" if to.is_default else f"{format_percent(to.threshold * 100)}%"
    ctrl._splitter.result_text = f'"{split.stripped_name}" threshold {done} {value}'


def record_threshold_change(ctrl, split, before: ThresholdState) -> None:
    """Put a threshold just set on the shared undo list."""
    history = getattr(ctrl, "_undo_history", None)
    if history is None:
        return
    after = ThresholdState(split)
    history.push(
        "threshold",
        lambda: _switch(ctrl, split, after, before, "back to"),
        lambda: _switch(ctrl, split, before, after, "set to"),
    )
