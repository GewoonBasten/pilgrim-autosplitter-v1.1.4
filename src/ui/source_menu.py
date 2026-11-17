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
"""Source menu: pick the capture source by name (replaces "Next source").

The button says "Select source" (see ui.source_button); clicking it lists
every source by name with a check next to the one in use, plus "Refresh
list". Hovering the button shows the source in use. Names come
from splitter.source_names in OpenCV's own order; where names can't be read,
sources that open are listed as "Source 0", "Source 1", ...
"""

from typing import List, Tuple

import cv2
import platform
from PyQt5.QtCore import QPoint
from PyQt5.QtWidgets import QAction, QMenu

import paths
import settings
from splitter.source_names import fallback_name, list_sources

def _probe_sources(limit: int = 10) -> List[Tuple[int, str]]:
    """Numbers that open, when names can't be read (like Next source did)."""
    found, misses, index = [], 0, 0
    while misses < 3 and index < limit:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            found.append((index, fallback_name(index)))
            misses = 0
        else:
            misses += 1
        cap.release()
        index += 1
    return found


# Check for the source in use: a bit bigger than Qt's, centered in the space
# left of the names and level with the text
_CHECK_SIZE = 12
_CHECK_LEFT = 9


def _check_style() -> str:
    theme = "dark" if settings.get_str("THEME") == "light" else "white"
    icon = (paths.resources_dir() / "icons" / f"check_{theme}.svg").as_posix()
    return (
        "QMenu#sourceMenu::indicator {"
        f" width: {_CHECK_SIZE}px; height: {_CHECK_SIZE}px; left: {_CHECK_LEFT}px; }}"
        "QMenu#sourceMenu::indicator:checked {"
        f' image: url("{icon}"); }}'
    )


class SourceMenu:
    def __init__(self, ctrl) -> None:
        self._ctrl = ctrl
        self._button = ctrl._main_window.next_source_button
        self._button.clicked.connect(self.show_menu)
        self._sources = self._read_sources()
        self.refresh_button_text()

    def _read_sources(self) -> List[Tuple[int, str]]:
        sources = list_sources()
        if sources is None:
            sources = _probe_sources()
        return sources

    def _current(self) -> int:
        return settings.get_int("LAST_CAPTURE_SOURCE_INDEX")

    def _name(self, index: int) -> str:
        return next((name for i, name in self._sources if i == index), fallback_name(index))

    def refresh_button_text(self) -> None:
        """The button always says "Select source"; hovering shows the one in use."""
        self._button.setToolTip(self._name(self._current()))

    def show_menu(self) -> None:
        menu = QMenu(self._button)
        menu.setObjectName("sourceMenu")
        menu.setStyleSheet(_check_style())
        current = self._current()
        if not self._sources:
            empty = QAction("No video sources found", menu)
            empty.setEnabled(False)
            menu.addAction(empty)
        for index, name in self._sources:
            action = QAction(name, menu)
            action.setCheckable(True)
            action.setChecked(index == current)
            action.triggered.connect(lambda _checked=False, i=index: self._choose(i))
            menu.addAction(action)
        menu.addSeparator()
        refresh = QAction("Refresh list", menu)
        refresh.triggered.connect(self._refresh_and_reopen)
        menu.addAction(refresh)
        menu.exec_(self._button.mapToGlobal(QPoint(0, self._button.height())))

    def _refresh_and_reopen(self) -> None:
        self._sources = self._read_sources()
        self.refresh_button_text()
        self.show_menu()

    def _choose(self, index: int) -> None:
        settings.set_value("LAST_CAPTURE_SOURCE_INDEX", index)
        self.refresh_button_text()
        self._ctrl._splitter.restart()
