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

"""Missed split window (Missplit hotkey, or Autosplitter Settings ▸ Missed splits).

When the autosplitter missed a split and you pressed the Missplit hotkey,
this shows the best match it saw for that split image, the frame that scored
it, and a threshold
that would have caught it (same rule as the threshold helper: near the middle
between that frame and the best frame before it, leaning slightly lower).
Apply it, or cancel if the frame shows the capture didn't catch the right
moment (then a lower threshold wouldn't help).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from splitter.threshold_helper import MissedSplit, apply_threshold, format_percent
from ui.window_chrome import disable_context_help, message_information, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Missed split"
_THUMB_W, _THUMB_H = 240, 180


def show_missed_split_dialog(
    ctrl: "UIController",
    select: Optional[MissedSplit] = None,
    take_focus: bool = True,
) -> None:
    """Show the missed splits (newest first), with ``select`` chosen.

    Non-modal: splitting carries on while it's open. From the Missplit hotkey
    it opens without taking focus, so the game keeps keyboard input.
    """
    misses = list(reversed(ctrl._splitter.missed_splits))
    if not misses:
        if take_focus:
            message_information(
                ctrl._main_window,
                _TITLE,
                "No missed splits yet.",
                "When the autosplitter misses a split, press the Missplit hotkey: "
                "it skips the split and shows how close it got, with a suggested "
                "threshold.",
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


def _thumb_label() -> QLabel:
    label = QLabel()
    label.setAlignment(Qt.AlignCenter)
    label.setFixedSize(_THUMB_W, _THUMB_H)
    return label


def _fit(pixmap: QPixmap) -> QPixmap:
    if pixmap.isNull():
        return pixmap
    return pixmap.scaled(_THUMB_W, _THUMB_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _frame_pixmap(frame) -> QPixmap:
    image = QImage(
        frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format_BGR888
    )
    return QPixmap.fromImage(image)  # copies the pixels


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


class _MissedSplitDialog(QDialog):
    def __init__(self, ctrl: "UIController", misses: List[MissedSplit]) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self._ctrl = ctrl
        self._misses = misses

        layout = QVBoxLayout(self)

        self._picker = QComboBox()
        for miss in misses:
            self._picker.addItem(
                f"{miss.name}  -  best {_pct(miss.peak)} "
                f"(threshold {_pct(miss.threshold)})  -  {miss.when:%H:%M:%S}"
            )
        self._picker.setVisible(len(misses) > 1)
        self._picker.currentIndexChanged.connect(self._show)
        layout.addWidget(self._picker)

        self._title = QLabel()
        bold = QFont(self._title.font())
        bold.setBold(True)
        self._title.setFont(bold)
        layout.addWidget(self._title)

        pictures = QHBoxLayout()
        self._split_thumb = _thumb_label()
        self._frame_thumb = _thumb_label()
        for thumb, caption in (
            (self._split_thumb, "Split image"),
            (self._frame_thumb, "Best match during the run"),
        ):
            column = QVBoxLayout()
            column.addWidget(thumb, alignment=Qt.AlignCenter)
            text = QLabel(caption)
            text.setAlignment(Qt.AlignCenter)
            column.addWidget(text, alignment=Qt.AlignCenter)
            pictures.addLayout(column)
        layout.addLayout(pictures)

        self._text = QLabel()
        self._text.setWordWrap(True)
        self._text.setTextFormat(Qt.PlainText)
        self._text.setMinimumWidth(2 * _THUMB_W + 20)
        layout.addWidget(self._text)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._apply_button = QPushButton()
        self._apply_button.clicked.connect(self._apply)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        cancel.setDefault(True)
        buttons.addWidget(self._apply_button)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

        self._show(0)

    def select(self, index: int) -> None:
        self._picker.setCurrentIndex(index)
        self._show(index)

    def _current(self) -> MissedSplit:
        return self._misses[max(0, self._picker.currentIndex())]

    def _show(self, _index: int) -> None:
        miss = self._current()
        self._title.setText(f'"{miss.name}" didn\'t autosplit')
        self._split_thumb.setPixmap(_fit(QPixmap(str(miss.split._path))))
        self._frame_thumb.setPixmap(_fit(_frame_pixmap(miss.frame)))

        reached = miss.peak >= miss.threshold
        suggestion = None if reached else miss.suggested_percent()
        if reached:
            lines = [
                f"Its best match was {_pct(miss.peak)}, which reached your threshold "
                f"of {_pct(miss.threshold)}, so the threshold isn't what stopped it. "
                "For a {b} split it also waits for the match to drop below the "
                "threshold again."
            ]
        else:
            lines = [
                f"Its best match was {_pct(miss.peak)}, under your threshold of "
                f"{_pct(miss.threshold)}, so it never split."
            ]
        if reached:
            pass
        elif suggestion is None:
            lines.append("There's no threshold that would safely catch this frame.")
        elif miss.best_before_peak is None:
            lines.append(
                f"A threshold of {format_percent(suggestion)}% would have caught it. "
                "That frame was the first one checked, so there's nothing earlier "
                "to compare with; this leaves a little room below it."
            )
        else:
            lines.append(
                f"A threshold of {format_percent(suggestion)}% would have caught it "
                f"while staying above the best frame before it "
                f"({_pct(miss.best_before_peak)}): near the middle of that range, "
                "leaning slightly lower."
            )
            if miss.peak - miss.best_before_peak < 0.005:
                lines.append(
                    "That range is very narrow, so it may split a frame early. The "
                    "Threshold helper with a burst gives a more precise picture."
                )
        lines.append(
            "Check the frame on the right first. If it isn't the moment it should "
            "have split on (the capture missed or stuttered), cancel: a lower "
            "threshold wouldn't help and could make it split early."
        )
        self._text.setText("\n\n".join(lines))

        self._apply_button.setEnabled(suggestion is not None)
        self._apply_button.setText(
            f"Set threshold to {format_percent(suggestion)}%"
            if suggestion is not None
            else "Set threshold"
        )

    def _apply(self) -> None:
        miss = self._current()
        if miss.peak >= miss.threshold:
            return
        suggestion = miss.suggested_percent()
        if suggestion is None:
            return
        if not Path(miss.split._path).is_file():
            message_warning(self, _TITLE, "That split image file no longer exists.")
            return
        try:
            new_path = apply_threshold(miss.split, suggestion)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't change the threshold.", str(exc))
            return
        try:
            self._ctrl._splitter.missed_splits.remove(miss)
        except ValueError:
            pass
        message_information(
            self,
            _TITLE,
            f"Threshold set to {format_percent(suggestion)}%.",
            f"Renamed to {new_path.name}. It's used from now on, no reload needed.",
        )
        self.accept()
