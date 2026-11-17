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
"""One undo list for the main window (Cmd/Ctrl+Z, Cmd/Ctrl+Shift+Z).

Crop changes and thresholds set from the threshold helper or the missed split
window go on the same list in the order they happen, so undo always takes
back whatever was done last.
"""

from typing import Callable, List, Tuple

MAX_UNDO = 100

Entry = Tuple[str, Callable[[], None], Callable[[], None]]  # kind, undo, redo


class UndoStack:
    """Ordered undo/redo of (kind, undo, redo) entries."""

    def __init__(self) -> None:
        self._undo: List[Entry] = []
        self._redo: List[Entry] = []

    def push(self, kind: str, undo: Callable[[], None], redo: Callable[[], None]) -> None:
        """Record something just done; anything undone before can't be redone."""
        self._undo.append((kind, undo, redo))
        del self._undo[:-MAX_UNDO]
        self._redo.clear()

    def undo(self) -> None:
        if self._undo:
            entry = self._undo.pop()
            entry[1]()
            self._redo.append(entry)

    def redo(self) -> None:
        if self._redo:
            entry = self._redo.pop()
            entry[2]()
            self._undo.append(entry)

    def drop(self, kind: str) -> None:
        """Forget entries of one kind (e.g. crop history after loading a profile)."""
        self._undo = [e for e in self._undo if e[0] != kind]
        self._redo = [e for e in self._redo if e[0] != kind]

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)


class UndoHistory(UndoStack):
    """UndoStack with the main window's Undo/Redo shortcuts."""

    def __init__(self, main_window) -> None:
        super().__init__()
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QKeySequence
        from PyQt5.QtWidgets import QShortcut

        self._undo_shortcut = QShortcut(QKeySequence.Undo, main_window)
        self._undo_shortcut.setContext(Qt.WindowShortcut)
        self._undo_shortcut.activated.connect(self.undo)
        self._redo_shortcut = QShortcut(QKeySequence.Redo, main_window)
        self._redo_shortcut.setContext(Qt.WindowShortcut)
        self._redo_shortcut.activated.connect(self.redo)
        self._refresh()

    def _refresh(self) -> None:
        self._undo_shortcut.setEnabled(self.can_undo())
        self._redo_shortcut.setEnabled(self.can_redo())

    def push(self, kind, undo, redo) -> None:
        super().push(kind, undo, redo)
        self._refresh()

    def undo(self) -> None:
        super().undo()
        self._refresh()

    def redo(self) -> None:
        super().redo()
        self._refresh()

    def drop(self, kind: str) -> None:
        super().drop(kind)
        self._refresh()
