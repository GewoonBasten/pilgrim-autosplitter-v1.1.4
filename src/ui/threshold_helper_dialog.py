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

"""Threshold helper window (Autosplitter Settings ▸ Threshold helper).

Shows the split image next to an empty frame slot. Clicking the slot picks
the burst frame where the split should trigger; the slot then shows that
frame with its match, one line tells how close the frames before it come, and
the threshold is filled in with the suggestion (see splitter.threshold_helper).
Set (or Enter) writes it into the file name; the splits don't reload.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PyQt5.QtCore import QLocale, QSize, Qt
from PyQt5.QtGui import QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
)

from splitter.threshold_helper import (
    ThresholdAnalysis,
    ThresholdState,
    analyze,
    apply_threshold,
    burst_frames_in,
    format_percent,
)
from ui import recent_folders
from ui.threshold_undo import record_threshold_change
from ui.window_chrome import disable_context_help, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Threshold helper"
_HINT = "Pick the burst frame where this split should trigger."
_THUMB = QSize(192, 144)  # 4:3, like the video and split panels


def run_threshold_helper(ctrl: "UIController") -> None:
    splits = ctrl._splitter.splits
    index = splits.current_image_index
    if index is None or index >= len(splits.list):
        message_warning(
            ctrl._main_window,
            _TITLE,
            "Load your split images first.",
            "The helper works on the split image that's currently shown.",
        )
        return
    open_threshold_helper(ctrl, splits.list[index])


def open_threshold_helper(
    ctrl: "UIController", split, frame_path: Optional[str] = None
) -> None:
    """Open the helper for ``split``; with ``frame_path``, that frame is chosen."""
    dialog = _ThresholdHelperDialog(ctrl, split)
    if frame_path:
        dialog.use_frame(frame_path)
    dialog.exec_()


def _pct(value: float) -> str:
    return f"{value:.2f}%"


def _thumbnail(path: str) -> QPixmap:
    """Image scaled to fit the thumbnail size (empty pixmap if unreadable)."""
    pixmap = QPixmap(path)
    if pixmap.isNull():
        return pixmap
    return pixmap.scaled(_THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("thresholdMuted")
    return label


class _ThresholdHelperDialog(QDialog):
    def __init__(self, ctrl: "UIController", split) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self._ctrl = ctrl
        self._split = split
        self._result: Optional[ThresholdAnalysis] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(0)
        layout.setSizeConstraint(QLayout.SetFixedSize)

        name = QLabel(split.stripped_name)
        bold = QFont(name.font())
        bold.setBold(True)
        name.setFont(bold)
        layout.addWidget(name, 0, Qt.AlignHCenter)
        layout.addSpacing(2)
        layout.addWidget(_muted(_HINT), 0, Qt.AlignHCenter)
        layout.addSpacing(14)

        # Split image | frame slot, with a caption under each
        pictures = QGridLayout()
        pictures.setHorizontalSpacing(14)
        pictures.setVerticalSpacing(5)

        split_thumb = QLabel()
        split_thumb.setObjectName("thresholdThumb")
        split_thumb.setFixedSize(_THUMB.width() + 2, _THUMB.height() + 2)
        split_thumb.setAlignment(Qt.AlignCenter)
        split_thumb.setPixmap(_thumbnail(split._path))
        pictures.addWidget(split_thumb, 0, 0)
        pictures.addWidget(_muted("Split image"), 1, 0, Qt.AlignHCenter)

        self._slot = QPushButton("Choose frame...")
        self._slot.setObjectName("thresholdFrameSlot")
        self._slot.setFixedSize(_THUMB.width() + 2, _THUMB.height() + 2)
        self._slot.setIconSize(_THUMB)
        self._slot.setCursor(Qt.PointingHandCursor)
        self._slot.setAutoDefault(False)
        self._slot.clicked.connect(self._choose_frame)
        pictures.addWidget(self._slot, 0, 1)
        self._slot_caption = _muted("Split frame")
        pictures.addWidget(self._slot_caption, 1, 1, Qt.AlignHCenter)
        centered = QHBoxLayout()
        centered.addStretch(1)
        centered.addLayout(pictures)
        centered.addStretch(1)
        layout.addLayout(centered)
        layout.addSpacing(12)

        # Best earlier frame (empty until a frame is picked)
        self._earlier = _muted(" ")
        self._earlier.setAlignment(Qt.AlignHCenter)
        layout.addWidget(self._earlier)
        layout.addSpacing(6)

        # Suggested threshold, centered; empty until a frame is picked
        threshold_row = QHBoxLayout()
        threshold_row.setSpacing(8)
        threshold_row.addStretch(1)
        threshold_row.addWidget(QLabel("Suggested threshold"))
        self._threshold = QDoubleSpinBox()
        self._threshold.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))
        self._threshold.setRange(0.0, 100.0)
        self._threshold.setDecimals(2)
        self._threshold.setSingleStep(0.1)
        self._threshold.setSuffix(" %")
        self._threshold.setSpecialValueText("–")  # shown at 0, i.e. not set yet
        self._threshold.setValue(0.0)
        self._threshold.setEnabled(False)
        self._threshold.setFixedWidth(100)
        threshold_row.addWidget(self._threshold)
        threshold_row.addStretch(1)
        layout.addLayout(threshold_row)
        layout.addSpacing(14)

        # Cancel / Set at the bottom right
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self._set = QPushButton("Set")
        self._set.clicked.connect(self._apply)
        self._set.setEnabled(False)
        for button in (cancel, self._set):
            button.setAutoDefault(False)
            button.setDefault(False)
        buttons.addWidget(cancel)
        buttons.addWidget(self._set)
        layout.addLayout(buttons)

    def keyPressEvent(self, event) -> None:
        """Enter applies once a frame is chosen; Escape cancels."""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._set.isEnabled():
                self._threshold.interpretText()
                self._apply()
            return
        super().keyPressEvent(event)

    def _choose_frame(self) -> None:
        frame_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose the burst frame where this split should trigger",
            recent_folders.start_dir(
                recent_folders.FRAME, self._ctrl._screenshot.burst_base_dir_str()
            ),
            "PNG images (*.png)",
        )
        if frame_path:
            recent_folders.remember(recent_folders.FRAME, frame_path)
            self.use_frame(frame_path)

    def use_frame(self, frame_path: str) -> None:
        """Score the burst around ``frame_path`` and fill in the suggestion."""
        try:
            result = analyze(
                self._split._path, burst_frames_in(Path(frame_path).parent), frame_path
            )
        except (ValueError, OSError) as exc:
            message_warning(self, _TITLE, "Couldn't check that burst.", str(exc))
            return
        self._result = result

        thumb = _thumbnail(frame_path)
        if not thumb.isNull():
            self._slot.setText("")
            self._slot.setIcon(QIcon(thumb))
        self._slot.setToolTip(f"{Path(frame_path).name}\nClick to pick another frame")
        self._slot.setProperty("chosen", True)
        self._slot.style().unpolish(self._slot)
        self._slot.style().polish(self._slot)
        self._earlier.setText(
            " "
            if result.best_before_index is None
            else f"Best earlier frame: {_pct(result.best_before_percent)}"
        )

        suggestion = result.suggested_percent
        if suggestion is None:
            # An earlier frame matches as well: no safe value, so start just
            # under your split frame and let you decide
            suggestion = math.floor(result.target_percent * 100) / 100
        self._threshold.setValue(suggestion)
        self._threshold.setEnabled(True)
        self._set.setEnabled(True)
        self._threshold.setFocus()
        self._threshold.selectAll()

    def _apply(self) -> None:
        value = round(self._threshold.value(), 2)
        before = ThresholdState(self._split)
        try:
            apply_threshold(self._split, value)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't change the threshold.", str(exc))
            return
        record_threshold_change(self._ctrl, self._split, before)
        self._ctrl._splitter.result_text = (
            f'"{self._split.stripped_name}" threshold set to {format_percent(value)}%'
        )
        self.accept()
