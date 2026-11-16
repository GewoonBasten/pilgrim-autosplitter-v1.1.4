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

"""Two-part Full | Minimal view switch (replaces the old Minimal view button)."""

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QSizePolicy, QWidget


class ViewModeSwitch(QPushButton):
    """Segmented switch: the highlighted half is the current view.

    Sits where the Minimal view button used to (the layouts set its geometry
    the same way). Emits ``mode_chosen(True)`` for Minimal, ``False`` for Full.

    The switch itself is a plain QPushButton, so its track is drawn exactly
    like every other button (on macOS that's a gradient with a light top
    edge, not the flat stylesheet color). The two halves cover it: the active
    half is transparent, so it looks like a normal button; the inactive half
    is dimmed like a disabled button until you hover over it. Styled in
    ui_style_sheet via the objectNames below.
    """

    mode_chosen = pyqtSignal(bool)

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewSwitch")
        self.setFocusPolicy(Qt.NoFocus)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.full_button = QPushButton("Full", self)
        self.full_button.setObjectName("viewSwitchFull")
        self.minimal_button = QPushButton("Minimal", self)
        self.minimal_button.setObjectName("viewSwitchMinimal")

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for button in (self.full_button, self.minimal_button):
            button.setCheckable(True)
            button.setFocusPolicy(Qt.NoFocus)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._group.addButton(button)
        # "Minimal" is the longer word: give it a bit more of the width
        layout.addWidget(self.full_button, 2)
        layout.addWidget(self.minimal_button, 3)

        self.full_button.setChecked(True)
        # toggled (not clicked): also fires when the switch is operated through
        # accessibility / keyboard, which toggles instead of clicking
        self.full_button.toggled.connect(
            lambda on: self.mode_chosen.emit(False) if on else None
        )
        self.minimal_button.toggled.connect(
            lambda on: self.mode_chosen.emit(True) if on else None
        )
        # A press on the switch itself (from accessibility/VoiceOver, which
        # reaches the switch rather than a half) flips to the other view
        self.clicked.connect(self._flip)

    def _flip(self) -> None:
        other = self.full_button if self.minimal_button.isChecked() else self.minimal_button
        other.setChecked(True)  # emits mode_chosen via toggled

    def set_minimal(self, minimal: bool) -> None:
        """Show which view is active (doesn't emit mode_chosen)."""
        target = self.minimal_button if minimal else self.full_button
        for button in (self.full_button, self.minimal_button):
            button.blockSignals(True)
        target.setChecked(True)
        for button in (self.full_button, self.minimal_button):
            button.blockSignals(False)
