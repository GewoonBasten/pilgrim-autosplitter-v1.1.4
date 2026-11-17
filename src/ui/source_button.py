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
"""The "Select source" button: a normal button with a small arrow on the right.

The arrow is painted inside the button as drawn by the style (no style sheet
padding), so the button looks exactly like its neighbours.
"""

from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPalette
from PyQt5.QtWidgets import QPushButton, QStyle, QStyleOptionButton, QStylePainter

TEXT = "Select source"
PAD_LEFT = 10
GAP = 7  # between the text and the arrow
ARROW_W = 6
ARROW_H = 3
PAD_RIGHT = 9


class SourceButton(QPushButton):
    def __init__(self, parent=None) -> None:
        super().__init__(TEXT, parent)

    def needed_width(self) -> int:
        """Width that fits the text plus the arrow's own room.

        Measured with the font the button really gets: the window's style
        sheet sets it, so make sure that has been applied first.
        """
        self.ensurePolished()
        text = QFontMetrics(self.font()).horizontalAdvance(TEXT)
        return PAD_LEFT + text + GAP + ARROW_W + PAD_RIGHT

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        """If the font changes after layout, grow to the left to fit again."""
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            needed = self.needed_width()
            if self.width() < needed:
                right = self.geometry().right()
                self.setGeometry(right - needed + 1, self.y(), needed, self.height())

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""  # button body only; text and arrow drawn below
        painter.drawControl(QStyle.CE_PushButton, option)

        shift = 2 if self.isDown() else 0  # follows the pressed-button nudge
        text_rect = self.rect().adjusted(
            PAD_LEFT + shift, shift, -(GAP + ARROW_W + PAD_RIGHT) + shift, shift
        )
        self.style().drawItemText(
            painter,
            text_rect,
            int(Qt.AlignLeft | Qt.AlignVCenter),
            option.palette,
            self.isEnabled(),
            TEXT,
            QPalette.ButtonText,
        )

        color = QColor(option.palette.color(QPalette.ButtonText))
        color.setAlphaF(0.8 if self.isEnabled() else 0.4)
        right = self.width() - PAD_RIGHT + shift
        top = self.height() / 2 - ARROW_H / 2 + 0.5 + shift
        arrow = QPainterPath()
        arrow.moveTo(QPointF(right - ARROW_W, top))
        arrow.lineTo(QPointF(right, top))
        arrow.lineTo(QPointF(right - ARROW_W / 2, top + ARROW_H))
        arrow.closeSubpath()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillPath(arrow, color)
