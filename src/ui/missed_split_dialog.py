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

"""Missed split window (opened by the Missplit hotkey).

Kept deliberately small: the split's best match vs its threshold, and an
editable new threshold pre-filled with the suggestion (same rule as the
threshold helper: near the middle between the best match and the best frame
before it, leaning slightly lower). Set it or cancel.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from splitter.threshold_helper import (
    MissedSplit,
    ThresholdState,
    apply_threshold,
    format_percent,
)
from ui.threshold_undo import record_threshold_change
from ui.window_chrome import disable_context_help, message_information, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Missed split"


def show_missed_split_dialog(
    ctrl: "UIController",
    select: Optional[MissedSplit] = None,
    take_focus: bool = True,
) -> None:
    """Show the missed splits (newest first), with ``select`` chosen.

    Non-modal: splitting carries on while it's open. From the Missplit hotkey
    it opens without taking focus, so the game keeps input.
    """
    misses = list(reversed(ctrl._splitter.missed_splits))
    if not misses:
        if take_focus:
            message_information(
                ctrl._main_window,
                _TITLE,
                "No missed splits yet.",
                "When the autosplitter misses a split, press the Missplit hotkey.",
            )
        return

    previous = getattr(ctrl, "_missed_split_dialog", None)
    if previous is not None:
        try:
            previous.close()
        except RuntimeError:
            pass

    dialog = _MissedSplitDialog(ctrl, misses)
    if select is not None and select in misses:
        dialog.select(misses.index(select))
    dialog.setModal(False)
    if not take_focus:
        dialog.setAttribute(Qt.WA_ShowWithoutActivating)
    ctrl._missed_split_dialog = dialog
    dialog.show()


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _default_threshold(miss: MissedSplit) -> float:
    """Suggested threshold in percent; the current one if there's nothing to lower."""
    if miss.peak < miss.threshold:
        suggestion = miss.suggested_percent()
        if suggestion is not None:
            return suggestion
    return round(miss.threshold * 100, 2)


class _MissedSplitDialog(QDialog):
    def __init__(self, ctrl: "UIController", misses: List[MissedSplit]) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self._ctrl = ctrl
        self._misses = misses
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        # Only when there's more than one miss to choose from
        self._picker = QComboBox()
        for miss in misses:
            self._picker.addItem(f"{miss.name}  ({miss.when:%H:%M:%S})")
        self._picker.setVisible(len(misses) > 1)
        self._picker.currentIndexChanged.connect(self._show)
        layout.addWidget(self._picker)

        self._name = QLabel()
        bold = QFont(self._name.font())
        bold.setBold(True)
        self._name.setFont(bold)
        layout.addWidget(self._name)

        self._scores = QLabel()
        layout.addWidget(self._scores)

        row = QHBoxLayout()
        row.addWidget(QLabel("New threshold:"))
        self._threshold = QDoubleSpinBox()
        self._threshold.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))
        self._threshold.setRange(0.0, 100.0)
        self._threshold.setDecimals(2)
        self._threshold.setSingleStep(0.1)
        self._threshold.setSuffix(" %")
        row.addWidget(self._threshold)
        row.addStretch(1)
        layout.addLayout(row)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        apply = QPushButton("Set")
        apply.clicked.connect(self._apply)
        # Only the threshold field is highlighted when the window opens (no
        # blue default button next to it); Enter is handled in keyPressEvent
        for button in (cancel, apply):
            button.setAutoDefault(False)
            button.setDefault(False)
        buttons.addWidget(cancel)
        buttons.addWidget(apply)
        layout.addLayout(buttons)

        self._show(0)
        self._threshold.setFocus()

    def keyPressEvent(self, event) -> None:
        """Enter/Return applies the threshold (there's no default button, so
        only the threshold field is highlighted); Escape still cancels."""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._threshold.interpretText()
            self._apply()
            return
        super().keyPressEvent(event)

    def select(self, index: int) -> None:
        self._picker.setCurrentIndex(index)
        self._show(index)

    def _current(self) -> MissedSplit:
        return self._misses[max(0, self._picker.currentIndex())]

    def _show(self, _index: int) -> None:
        miss = self._current()
        self._name.setText(miss.name)
        self._scores.setText(
            f"Best match {_pct(miss.peak)}  ·  threshold {_pct(miss.threshold)}"
        )
        self._threshold.setValue(_default_threshold(miss))

    def _apply(self) -> None:
        miss = self._current()
        value = round(self._threshold.value(), 2)
        if not Path(miss.split._path).is_file():
            message_warning(self, _TITLE, "That split image file no longer exists.")
            return
        before = ThresholdState(miss.split)
        try:
            apply_threshold(miss.split, value)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't change the threshold.", str(exc))
            return
        try:
            self._ctrl._splitter.missed_splits.remove(miss)
        except ValueError:
            pass
        record_threshold_change(self._ctrl, miss.split, before)
        self._ctrl._splitter.result_text = (
            f'"{miss.name}" threshold set to {format_percent(value)}%'
        )
        self.accept()
