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

"""Threshold helper dialog: suggest a split image's threshold from a burst.

Flow: Autosplitter Settings ▸ Threshold helper... ▸ pick the burst frame the
current split image should trigger on ▸ see how the split image scores on
that frame and on every frame before it, plus a suggested threshold
(see splitter.threshold_helper), and optionally write it into the file name.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from splitter.threshold_helper import (
    ThresholdAnalysis,
    analyze,
    burst_frames_in,
    format_percent,
    name_with_threshold,
)
from ui.window_chrome import disable_context_help, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Threshold helper"
_THUMB_W, _THUMB_H = 200, 150
_ROWS_BEFORE, _ROWS_AFTER = 12, 3


def run_threshold_helper(ctrl: "UIController") -> None:
    """Ask for the split frame, analyze it, and show the result."""
    mw = ctrl._main_window
    splits = ctrl._splitter.splits
    index = splits.current_image_index
    if index is None or index >= len(splits.list):
        message_warning(
            mw,
            _TITLE,
            "Load your split images first.",
            "The helper works on the split image that's currently shown.",
        )
        return
    split = splits.list[index]

    frame_path, _ = QFileDialog.getOpenFileName(
        mw,
        f'Pick the burst frame where "{split.stripped_name}" should split',
        ctrl._screenshot.burst_base_dir_str(),
        "PNG images (*.png)",
    )
    if not frame_path:
        return

    try:
        frames = burst_frames_in(Path(frame_path).parent)
        result = analyze(split._path, frames, frame_path)
    except (ValueError, OSError) as exc:
        message_warning(mw, _TITLE, "Couldn't check that burst.", str(exc))
        return

    dialog = _ThresholdHelperDialog(ctrl, split, result)
    dialog.exec_()


def _thumb(path) -> QLabel:
    label = QLabel()
    label.setAlignment(Qt.AlignCenter)
    label.setFixedSize(_THUMB_W, _THUMB_H)
    pixmap = QPixmap(str(path))
    if not pixmap.isNull():
        label.setPixmap(
            pixmap.scaled(_THUMB_W, _THUMB_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
    return label


def _column(image_path, caption: str) -> QVBoxLayout:
    column = QVBoxLayout()
    column.addWidget(_thumb(image_path), alignment=Qt.AlignCenter)
    text = QLabel(caption)
    text.setAlignment(Qt.AlignCenter)
    text.setWordWrap(True)
    text.setFixedWidth(_THUMB_W)
    column.addWidget(text, alignment=Qt.AlignCenter)
    return column


def _pct(value: float) -> str:
    return f"{value:.2f}%"


class _ThresholdHelperDialog(QDialog):
    def __init__(self, ctrl: "UIController", split, result: ThresholdAnalysis) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self._ctrl = ctrl
        self._split = split
        self._result = result

        layout = QVBoxLayout(self)

        title = QLabel(f'Threshold for "{split.stripped_name}"')
        bold = QFont(title.font())
        bold.setBold(True)
        title.setFont(bold)
        layout.addWidget(title)

        # Pictures: split image, the frame it should split on, closest earlier
        pictures = QHBoxLayout()
        target = result.scores[result.target_index]
        pictures.addLayout(_column(split._path, "Split image"))
        pictures.addLayout(
            _column(target.path, f"Split frame ({target.path.stem})\n{_pct(target.percent)}")
        )
        if result.best_before_index is not None:
            before = result.scores[result.best_before_index]
            pictures.addLayout(
                _column(
                    before.path,
                    f"Closest earlier frame ({before.path.stem})\n{_pct(before.percent)}",
                )
            )
        layout.addLayout(pictures)

        verdict = QLabel(self._verdict_text())
        verdict.setWordWrap(True)
        verdict.setTextFormat(Qt.PlainText)
        verdict.setMinimumWidth(3 * _THUMB_W)
        layout.addWidget(verdict)

        layout.addWidget(self._score_table())

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._apply_button = QPushButton("Set threshold in file name")
        self._apply_button.setEnabled(result.suggested_percent is not None)
        self._apply_button.clicked.connect(self._apply)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        close.setDefault(True)
        buttons.addWidget(self._apply_button)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _verdict_text(self) -> str:
        r = self._result
        current = float(self._split.threshold) * 100
        lines = []
        if r.suggested_percent is None:
            before = r.scores[r.best_before_index]
            lines.append(
                f"No threshold works for this frame: {before.path.stem}, before your "
                f"split frame, matches as well or better ({_pct(before.percent)} vs "
                f"{_pct(r.target_percent)}). Any threshold that catches your frame "
                "would split there first."
            )
            lines.append(
                "A mask that only shows what changes on the split frame, or a "
                "split image taken from this exact frame, would fix this."
            )
        elif r.best_before_percent is None:
            lines.append(
                f"Suggested threshold: {_pct(r.suggested_percent)}. The burst has no "
                "frames before your split frame, so this only leaves room below it. "
                "Take a burst that starts a bit earlier for a safer suggestion."
            )
        else:
            below = r.target_percent - r.suggested_percent
            above = r.suggested_percent - r.best_before_percent
            lines.append(
                f"Suggested threshold: {_pct(r.suggested_percent)}. That's {below:.2f} "
                f"points below your split frame and {above:.2f} above the closest "
                "earlier frame: near the middle, leaning slightly lower because the "
                "split frame can score a little lower in a live run."
            )
            if r.margin is not None and r.margin < 0.5:
                lines.append(
                    f"The safe range is only {r.margin:.2f} points wide, so small "
                    "differences in a run could still make it split early or miss. "
                    "A tighter mask would widen it."
                )

        lines.append(f"Current threshold: {_pct(current)}.")
        if r.best_before_percent is not None and current <= r.best_before_percent:
            before = r.scores[r.best_before_index]
            lines.append(
                f"With the current threshold it would already split on {before.path.stem}."
            )
        elif current > r.target_percent:
            lines.append("With the current threshold it would not split on this frame.")
        return "\n\n".join(lines)

    def _score_table(self) -> QTableWidget:
        r = self._result
        first = max(0, r.target_index - _ROWS_BEFORE)
        last = min(len(r.scores), r.target_index + _ROWS_AFTER + 1)
        rows = r.scores[first:last]

        table = QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["Frame", "Match", ""])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)

        for row, score in enumerate(rows):
            index = first + row
            note = ""
            if index == r.target_index:
                note = "split frame"
            elif index == r.best_before_index:
                note = "closest earlier"
            elif index > r.target_index:
                note = "after (doesn't matter)"
            items = [
                QTableWidgetItem(score.path.stem),
                QTableWidgetItem(_pct(score.percent)),
                QTableWidgetItem(note),
            ]
            if index in (r.target_index, r.best_before_index):
                for item in items:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
            for column, item in enumerate(items):
                table.setItem(row, column, item)

        table.setMinimumHeight(min(10, len(rows)) * 24 + 30)
        table.scrollToItem(table.item(r.target_index - first, 0))
        return table

    def _apply(self) -> None:
        r = self._result
        old_path = Path(self._split._path)
        new_name = name_with_threshold(old_path.name, r.suggested_percent)
        new_path = old_path.with_name(new_name)
        if new_path == old_path:
            self.accept()
            return
        if new_path.exists():
            message_warning(self, _TITLE, f"A file named {new_name} already exists.")
            return

        confirm = QMessageBox(self)
        disable_context_help(confirm)
        confirm.setIcon(QMessageBox.Question)
        confirm.setWindowTitle(_TITLE)
        confirm.setText(
            f"Set the threshold to {format_percent(r.suggested_percent)}%?"
        )
        confirm.setInformativeText(
            f"Renames {old_path.name}\nto {new_name}\n\n"
            "Your splits reload and start again at the first split."
        )
        confirm.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        confirm.setDefaultButton(QMessageBox.Yes)
        if confirm.exec_() != QMessageBox.Yes:
            return

        try:
            old_path.rename(new_path)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't rename the split image.", str(exc))
            return
        self._ctrl._request_reset_splits()
        self.accept()
