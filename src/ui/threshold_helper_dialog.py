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

"""Threshold helper window (Autosplitter Settings ▸ Threshold helper...).

Opens with a short explanation and a button to choose the burst frame the
current split image should trigger on. Then shows the split frame's score,
the best earlier frame's score, the current threshold, and an editable new
threshold pre-filled with the suggestion (see splitter.threshold_helper).
Set (or Enter) writes it into the file name; the splits don't reload.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from splitter.threshold_helper import (
    ThresholdAnalysis,
    analyze,
    apply_threshold,
    burst_frames_in,
    format_percent,
)
from ui.window_chrome import disable_context_help, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Threshold helper"
_EXPLANATION = (
    "Choose the frame from a burst where this split should trigger. The "
    "helper compares the split image with that frame and the frames before "
    "it. Frames outside the burst aren't checked, so the suggestion stays "
    "close to the split frame."
)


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
    _ThresholdHelperDialog(ctrl, splits.list[index]).exec_()


def _pct(value: float) -> str:
    return f"{value:.2f}%"


class _ThresholdHelperDialog(QDialog):
    def __init__(self, ctrl: "UIController", split) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self.setMinimumWidth(440)
        self._ctrl = ctrl
        self._split = split
        self._result: Optional[ThresholdAnalysis] = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        name = QLabel(split.stripped_name)
        bold = QFont(name.font())
        bold.setBold(True)
        name.setFont(bold)
        layout.addWidget(name)

        explanation = QLabel(_EXPLANATION)
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        choose_row = QHBoxLayout()
        choose = QPushButton("Choose split frame...")
        choose.setAutoDefault(False)
        choose.clicked.connect(self._choose_frame)
        choose_row.addWidget(choose)
        self._chosen = QLabel("")
        choose_row.addWidget(self._chosen, 1)
        layout.addLayout(choose_row)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(6)
        self._split_score = QLabel("–")
        self._earlier_score = QLabel("–")
        form.addRow("Split frame", self._split_score)
        form.addRow("Best earlier frame", self._earlier_score)
        form.addRow("Current threshold", QLabel(_pct(float(split.threshold) * 100)))
        self._threshold = QDoubleSpinBox()
        self._threshold.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))
        self._threshold.setRange(0.0, 100.0)
        self._threshold.setDecimals(2)
        self._threshold.setSingleStep(0.1)
        self._threshold.setSuffix(" %")
        self._threshold.setValue(round(float(split.threshold) * 100, 2))
        self._threshold.setEnabled(False)
        form.addRow("New threshold", self._threshold)
        layout.addLayout(form)

        buttons = QHBoxLayout()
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
            self._ctrl._screenshot.burst_base_dir_str(),
            "PNG images (*.png)",
        )
        if not frame_path:
            return
        try:
            result = analyze(
                self._split._path, burst_frames_in(Path(frame_path).parent), frame_path
            )
        except (ValueError, OSError) as exc:
            message_warning(self, _TITLE, "Couldn't check that burst.", str(exc))
            return

        self._result = result
        self._chosen.setText(Path(frame_path).stem)
        self._split_score.setText(_pct(result.target_percent))
        if result.best_before_index is None:
            self._earlier_score.setText("none in this burst")
        else:
            self._earlier_score.setText(_pct(result.best_before_percent))

        suggestion = result.suggested_percent
        if suggestion is None:
            # An earlier frame matches as well: no safe value; start from the
            # current threshold and let the user decide
            suggestion = round(float(self._split.threshold) * 100, 2)
            self._earlier_score.setText(
                f"{_pct(result.best_before_percent)}  (as high as the split frame)"
            )
        self._threshold.setValue(suggestion)
        self._threshold.setEnabled(True)
        self._set.setEnabled(True)
        self._threshold.setFocus()
        self._threshold.selectAll()

    def _apply(self) -> None:
        value = round(self._threshold.value(), 2)
        try:
            apply_threshold(self._split, value)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't change the threshold.", str(exc))
            return
        self._ctrl._splitter.result_text = (
            f'"{self._split.stripped_name}" threshold set to {format_percent(value)}%'
        )
        self.accept()
