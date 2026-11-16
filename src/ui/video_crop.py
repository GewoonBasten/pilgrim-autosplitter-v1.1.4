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

"""Video crop inset spinboxes with undo/redo.

Insets are stored in pixels together with the capture size they were set at
(``VIDEO_CROP_REF_WIDTH``/``HEIGHT``). The spinboxes always show the insets at
the current capture size, so when OBS switches the card from 1920 to 2048
wide, the numbers follow and the same part of the picture stays cropped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut

import settings
from splitter.crop_scale import scale_insets, valid_size

if TYPE_CHECKING:
    from ui.ui_controller import UIController

MAX_VIDEO_CROP_UNDO = 100

Insets = Tuple[int, int, int, int]
Size = Optional[Tuple[int, int]]
# Stored crop: insets plus the capture size they were set at (None = unknown)
CropState = Tuple[Insets, Size]

_INSET_KEYS = (
    "VIDEO_CROP_INSET_LEFT",
    "VIDEO_CROP_INSET_RIGHT",
    "VIDEO_CROP_INSET_TOP",
    "VIDEO_CROP_INSET_BOTTOM",
)


class VideoCropController:
    """Crop inset UI, persistence, and undo/redo stacks."""

    def __init__(self, controller: "UIController") -> None:
        self._ctrl = controller
        self._undo_stack: List[CropState] = []
        self._redo_stack: List[CropState] = []
        self._state: CropState = ((0, 0, 0, 0), None)
        self._shown_size: Size = None
        self._undo_guard = False
        mw = controller._main_window
        self._undo_shortcut = QShortcut(QKeySequence.Undo, mw)
        self._undo_shortcut.setContext(Qt.WindowShortcut)
        self._undo_shortcut.activated.connect(self.undo)
        self._redo_shortcut = QShortcut(QKeySequence.Redo, mw)
        self._redo_shortcut.setContext(Qt.WindowShortcut)
        self._redo_shortcut.activated.connect(self.redo)
        self.sync_from_settings()

    def wire_controls(self) -> None:
        """Crop inset spinboxes (pixels trimmed per capture edge before resize)."""
        mw = self._ctrl._main_window
        mw.video_crop_spin_left.valueChanged.connect(self.on_spin_changed)
        mw.video_crop_spin_right.valueChanged.connect(self.on_spin_changed)
        mw.video_crop_spin_up.valueChanged.connect(self.on_spin_changed)
        mw.video_crop_spin_down.valueChanged.connect(self.on_spin_changed)
        mw.video_crop_btn_reset.clicked.connect(self.reset_insets)

        mw.setTabOrder(mw.video_crop_spin_left, mw.video_crop_spin_right)
        mw.setTabOrder(mw.video_crop_spin_right, mw.video_crop_spin_up)
        mw.setTabOrder(mw.video_crop_spin_up, mw.video_crop_spin_down)
        mw.setTabOrder(mw.video_crop_spin_down, mw.split_threshold_spin)
        mw.setTabOrder(mw.split_threshold_spin, mw.split_delay_spin)
        mw.setTabOrder(mw.split_delay_spin, mw.split_loop_spin)
        mw.setTabOrder(mw.split_loop_spin, mw.split_pause_spin)
        mw.setTabOrder(mw.split_pause_spin, mw.split_type_menu_button)

    # Capture size

    def _capture_size(self) -> Size:
        """Raw capture size right now, or None when there's no video."""
        splitter = getattr(self._ctrl, "_splitter", None)
        return valid_size(getattr(splitter, "source_size", None))

    def _shown(self, state: CropState) -> Insets:
        """Insets of ``state`` as they apply at the current capture size."""
        insets, ref = state
        return scale_insets(insets, ref, self._capture_size())

    def refresh_for_capture_size(self) -> None:
        """Follow capture size changes (call from the UI poll).

        Updates the numbers in the spinboxes, and gives a crop whose
        reference size isn't known yet (set before this existed) the current
        capture size, which is the size it was made for.
        """
        size = self._capture_size()
        if size is None or size == self._shown_size:
            return
        insets, ref = self._state
        if ref is None:
            self._state = (insets, size)
            self._persist_ref(size)
        self._shown_size = size
        self._undo_guard = True
        try:
            self.apply_tuple_to_widgets(self._shown(self._state))
        finally:
            self._undo_guard = False
        self._update_reset_enabled()

    # Widgets and settings

    def tuple_from_widgets(self) -> Insets:
        mw = self._ctrl._main_window
        return (
            int(mw.video_crop_spin_left.value()),
            int(mw.video_crop_spin_right.value()),
            int(mw.video_crop_spin_up.value()),
            int(mw.video_crop_spin_down.value()),
        )

    def _persist_ref(self, ref: Size) -> None:
        width, height = ref if ref is not None else (0, 0)
        settings.set_value("VIDEO_CROP_REF_WIDTH", width)
        settings.set_value("VIDEO_CROP_REF_HEIGHT", height)

    def persist_tuple(self, tup: Insets, ref: Size = None) -> None:
        for key, value in zip(_INSET_KEYS, tup):
            settings.set_value(key, value)
        self._persist_ref(ref)

    def _persist_state(self, state: CropState) -> None:
        self.persist_tuple(*state)

    def apply_tuple_to_widgets(self, tup: Insets) -> None:
        mw = self._ctrl._main_window
        spins = (
            mw.video_crop_spin_left,
            mw.video_crop_spin_right,
            mw.video_crop_spin_up,
            mw.video_crop_spin_down,
        )
        for spin, val in zip(spins, tup):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

    def _show_state(self, state: CropState) -> None:
        self._undo_guard = True
        try:
            self.apply_tuple_to_widgets(self._shown(state))
            self._state = state
            self._persist_state(state)
        finally:
            self._undo_guard = False
        self._update_shortcuts()
        self._update_reset_enabled()

    def _trim_undo_stack(self) -> None:
        while len(self._undo_stack) > MAX_VIDEO_CROP_UNDO:
            self._undo_stack.pop(0)

    def _trim_redo_stack(self) -> None:
        while len(self._redo_stack) > MAX_VIDEO_CROP_UNDO:
            self._redo_stack.pop(0)

    def _update_shortcuts(self) -> None:
        self._undo_shortcut.setEnabled(bool(self._undo_stack))
        self._redo_shortcut.setEnabled(bool(self._redo_stack))

    def _update_reset_enabled(self) -> None:
        self._ctrl._main_window.video_crop_btn_reset.setEnabled(
            self.tuple_from_widgets() != (0, 0, 0, 0)
        )

    # Edits

    def on_spin_changed(self, _value: int) -> None:
        if self._undo_guard:
            return
        curr = self.tuple_from_widgets()
        if curr == self._shown(self._state):
            return
        self._redo_stack.clear()
        self._undo_stack.append(self._state)
        self._trim_undo_stack()
        # What you see is what's stored: the numbers are at the current size
        size = self._capture_size()
        self._state = (curr, size if size is not None else self._state[1])
        self._persist_state(self._state)
        self._update_shortcuts()
        self._update_reset_enabled()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(self._state)
        self._trim_redo_stack()
        self._show_state(self._undo_stack.pop())

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(self._state)
        self._trim_undo_stack()
        self._show_state(self._redo_stack.pop())

    def reset_insets(self) -> None:
        """All-zero insets means full frame (no crop)."""
        self._redo_stack.clear()
        if self._state[0] != (0, 0, 0, 0):
            self._undo_stack.append(self._state)
            self._trim_undo_stack()
        size = self._capture_size()
        self._show_state(((0, 0, 0, 0), size if size is not None else self._state[1]))

    def sync_from_settings(self) -> None:
        """Load crop spinboxes from persisted settings without emitting signals."""
        insets = tuple(settings.get_int_nonneg(key) for key in _INSET_KEYS)
        ref = valid_size(
            (
                settings.get_int_nonneg("VIDEO_CROP_REF_WIDTH"),
                settings.get_int_nonneg("VIDEO_CROP_REF_HEIGHT"),
            )
        )
        self._state = (insets, ref)  # type: ignore[assignment]
        self._shown_size = None
        self._undo_guard = True
        try:
            self.apply_tuple_to_widgets(self._shown(self._state))
            self._undo_stack.clear()
            self._redo_stack.clear()
        finally:
            self._undo_guard = False
        self._update_shortcuts()
        self._update_reset_enabled()
        self.refresh_for_capture_size()
