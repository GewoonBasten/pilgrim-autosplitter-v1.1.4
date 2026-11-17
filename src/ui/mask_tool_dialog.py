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
"""Mask tool window (Autosplitter Settings ▸ Mask tool).

Two rows on top pick the mask (a split image someone shared; its
transparency is the mask) and your own frame. Below, a big preview of your
frame with a box around each mask island, and the masked area zoomed in from
both images (Mask over Yours), so even one-pixel masks can be checked.

No match percentage is shown: capture cards differ in color, so comparing
your frame with the sender's pixels says little. The threshold helper scores
your own frames after export.

Export asks where to save, starting in your split folder with your existing
image for this split (or the mask's name without its threshold). Saved in the
split folder, the splits reload and the threshold helper opens on it with
your frame already chosen.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy
from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import settings
from splitter import mask_tool
from ui import recent_folders
from ui.threshold_helper_dialog import open_threshold_helper
from ui.window_chrome import disable_context_help, message_warning

if TYPE_CHECKING:
    from ui.ui_controller import UIController

_TITLE = "Mask tool"
_HINT = "Pick the split image you got, then your own frame where it should split."
_PREVIEW = (480, 360)  # 1.5x the comparison size
_ZOOM = (200, 176)
_GAP = 6  # between the two zoom pictures; 2 * (176 + 2) + 6 = 362 = preview + border
_SPACING = 12


def run_mask_tool(ctrl: "UIController") -> None:
    folder = settings.get_str("LAST_IMAGE_DIR")
    if folder in ("", "None", None) or not Path(folder).is_dir():
        message_warning(
            ctrl._main_window,
            _TITLE,
            "Choose your split image folder first.",
            "The new split image is saved there.",
        )
        return
    _MaskToolDialog(ctrl, Path(folder)).exec_()


def _pixmap(image: numpy.ndarray) -> QPixmap:
    image = numpy.ascontiguousarray(image)
    qimage = QImage(
        image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format_BGR888
    )
    return QPixmap.fromImage(qimage.copy())


def _tagged(pixmap: QPixmap, text: str, font: QFont) -> QPixmap:
    """Draw a small label in the top-left corner of ``pixmap``.

    Drawn into the picture rather than as a separate widget, so its size
    always fits the text (a widget label got cut off).
    """
    out = QPixmap(pixmap)
    painter = QPainter(out)
    tag_font = QFont(font)
    tag_font.setPixelSize(12)
    painter.setFont(tag_font)
    metrics = painter.fontMetrics()
    box = QRect(6, 4, metrics.horizontalAdvance(text) + 10, metrics.height() + 2)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(44, 44, 44, 190))
    painter.drawRoundedRect(box, 3, 3)
    painter.setPen(QColor(221, 221, 221))
    painter.drawText(box, Qt.AlignCenter, text)
    painter.end()
    return out


def _blank(size) -> QPixmap:
    pixmap = QPixmap(size[0], size[1])
    pixmap.fill(Qt.transparent)
    return pixmap


def _same_file(a: Path, b: Path) -> bool:
    """Same file on disk (macOS paths ignore upper/lower case)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


class _SavedSplit:
    """The just-saved split image, as the threshold helper needs it.

    The helper works on this directly, so it doesn't depend on the image
    being found among the loaded splits.
    """

    def __init__(self, path: Path) -> None:
        self._path = str(path)
        self.name = path.stem
        self.stripped_name = mask_tool.split_key(path.name)
        percent = mask_tool.threshold_in_name(path.name)
        self.threshold_is_default = percent is None
        self.threshold = (
            settings.get_float("DEFAULT_THRESHOLD") if percent is None else percent / 100
        )


def _muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("thresholdMuted")
    return label


def _picture(size) -> QLabel:
    label = QLabel()
    label.setObjectName("thresholdThumb")
    label.setFixedSize(size[0] + 2, size[1] + 2)
    label.setAlignment(Qt.AlignCenter)
    return label


class _FileRow(QWidget):
    """Recessed row: what it is, the chosen file's name, and a button."""

    def __init__(self, caption: str, on_click) -> None:
        super().__init__()
        self.setObjectName("maskFileRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 4, 4)
        row.setSpacing(8)
        row.addWidget(_muted(caption))
        self._name = QLabel("")
        row.addWidget(self._name, 1)
        self._button = QPushButton("Choose")
        self._button.setAutoDefault(False)
        self._button.clicked.connect(on_click)
        row.addWidget(self._button)

    def show_file(self, path: Path, shown_name: str) -> None:
        width = max(40, self._name.width())
        self._name.setText(
            self._name.fontMetrics().elidedText(shown_name, Qt.ElideMiddle, width)
        )
        self._name.setToolTip(str(path))
        self._button.setText("Change")


class _MaskToolDialog(QDialog):
    def __init__(self, ctrl: "UIController", folder: Path) -> None:
        super().__init__(ctrl._main_window)
        disable_context_help(self)
        self.setWindowTitle(_TITLE)
        self.setStyleSheet(ctrl._get_style_sheet())
        self._ctrl = ctrl
        self._folder = folder
        self._shared_path: Optional[Path] = None
        self._shared: Optional[numpy.ndarray] = None
        self._alpha: Optional[numpy.ndarray] = None
        self._frame_path: Optional[Path] = None
        self._frame: Optional[numpy.ndarray] = None
        width = _PREVIEW[0] + 2 + _SPACING + _ZOOM[0] + 2

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(0)
        layout.setSizeConstraint(QLayout.SetFixedSize)

        title = QLabel("Split image from a shared mask")
        bold = QFont(title.font())
        bold.setBold(True)
        title.setFont(bold)
        layout.addWidget(title)
        layout.addSpacing(2)
        layout.addWidget(_muted(_HINT))
        layout.addSpacing(12)

        files = QHBoxLayout()
        files.setSpacing(10)
        self._shared_row = _FileRow("Mask", self._choose_shared)
        self._frame_row = _FileRow("Your frame", self._choose_frame)
        for file_row in (self._shared_row, self._frame_row):
            file_row.setFixedWidth((width - 10) // 2)
            files.addWidget(file_row)
        layout.addLayout(files)
        layout.addSpacing(12)

        pictures = QHBoxLayout()
        pictures.setSpacing(_SPACING)
        self._preview = _picture(_PREVIEW)
        self._preview.setText("Pick both images to see where the mask lands")
        pictures.addWidget(self._preview)
        zooms = QVBoxLayout()
        zooms.setSpacing(_GAP)
        self._zoom_shared = self._zoom_picture("Mask")
        self._zoom_yours = self._zoom_picture("Yours")
        zooms.addWidget(self._zoom_shared)
        zooms.addWidget(self._zoom_yours)
        pictures.addLayout(zooms)
        layout.addLayout(pictures)
        layout.addSpacing(12)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        bottom.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self._export = QPushButton("Export")
        self._export.clicked.connect(self._export_image)
        self._export.setEnabled(False)
        for button in (cancel, self._export):
            button.setAutoDefault(False)
            button.setDefault(False)
        bottom.addWidget(cancel)
        bottom.addWidget(self._export)
        layout.addLayout(bottom)

    def _zoom_picture(self, tag_text: str) -> QLabel:
        picture = _picture(_ZOOM)
        picture.setPixmap(_tagged(_blank(_ZOOM), tag_text, self.font()))
        return picture

    def _show_zoom(self, picture: QLabel, image: numpy.ndarray, tag_text: str) -> None:
        box = mask_tool.zoom_box(self._alpha, _ZOOM[0] / _ZOOM[1])
        zoomed = _pixmap(mask_tool.zoom(image, self._alpha, box, _ZOOM))
        picture.setPixmap(_tagged(zoomed, tag_text, self.font()))

    def keyPressEvent(self, event) -> None:
        """Enter exports once both images are chosen; Escape cancels."""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._export.isEnabled():
                self._export_image()
            return
        super().keyPressEvent(event)

    # Choosing

    def _choose_shared(self) -> None:
        start = recent_folders.start_dir(recent_folders.MASK, str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the split image you got", start, "PNG images (*.png)"
        )
        if not path:
            return
        recent_folders.remember(recent_folders.MASK, path)
        try:
            shared, alpha = mask_tool.read_shared(path)
        except ValueError as exc:
            message_warning(self, _TITLE, "Can't use that image as a mask.", str(exc))
            return
        self._shared_path, self._shared, self._alpha = Path(path), shared, alpha
        self._shared_row.show_file(self._shared_path, mask_tool.split_key(Path(path).name))
        self._refresh()

    def _choose_frame(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose your frame where this split should trigger",
            recent_folders.start_dir(
                recent_folders.FRAME, self._ctrl._screenshot.burst_base_dir_str()
            ),
            "PNG images (*.png)",
        )
        if not path:
            return
        recent_folders.remember(recent_folders.FRAME, path)
        try:
            frame = mask_tool.read_frame(path)
        except ValueError as exc:
            message_warning(self, _TITLE, "Can't use that frame.", str(exc))
            return
        self._frame_path, self._frame = Path(path), frame
        self._frame_row.show_file(self._frame_path, Path(path).stem)
        self._refresh()

    def _refresh(self) -> None:
        if self._shared_path is not None:
            self._show_zoom(self._zoom_shared, self._shared, "Mask")
            if self._frame is not None:
                self._show_zoom(self._zoom_yours, self._frame, "Yours")
        if self._alpha is None or self._frame is None:
            return
        self._preview.setPixmap(
            _pixmap(mask_tool.preview(self._frame, self._alpha, _PREVIEW))
        )
        self._export.setEnabled(True)

    # Exporting

    def _export_image(self) -> None:
        # Start at your own image for this split (replacing it is then one
        # click), or the mask's name without its threshold; any name works
        existing = mask_tool.existing_split(self._folder, self._shared_path)
        suggested = existing or self._folder / mask_tool.export_name(self._shared_path)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the new split image", str(suggested), "PNG images (*.png)"
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".png":
            target = target.with_name(target.name + ".png")
        try:
            mask_tool.save(target, self._frame, self._alpha)
        except OSError as exc:
            message_warning(self, _TITLE, "Couldn't save the split image.", str(exc))
            return
        self.accept()

        # Straight on to your own threshold for the new image, with your burst
        open_threshold_helper(
            self._ctrl, _SavedSplit(target), frame_path=str(self._frame_path)
        )
        # In the split folder: load it (with the name the helper gave it)
        if _same_file(target.parent, self._folder):
            self._ctrl._request_reset_splits()
