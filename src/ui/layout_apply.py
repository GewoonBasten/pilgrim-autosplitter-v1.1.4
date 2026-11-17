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

"""Apply full main-window layout from an ``AspectLayoutPreset``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtCore import QRect

TITLE_GAP = 6  # free space between "Video feed" and the buttons beside it


def fit_left_of(x: int, width: int, limit_right: int, min_x: int):
    """Keep a box [x, x + width) left of ``limit_right``.

    Moves it left first; only if that would pass ``min_x`` does it get
    narrower. Boxes already clear of the limit are left as they are.
    """
    if x + width <= limit_right:
        return x, width
    new_x = max(min_x, limit_right - width)
    return new_x, max(1, min(width, limit_right - new_x))

from ui.layout_presets import (
    AspectLayoutPreset,
    BOTTOM_BLOCK_LIFT_PX,
    STRIP_GAP_BELOW_VIEWPORT_PX,
)

if TYPE_CHECKING:
    from ui.ui_controller import UIController


def apply_aspect_layout(ctrl: "UIController", preset: AspectLayoutPreset) -> None:
    """Place chrome, viewports, bottom rows, and strip panels for one aspect ratio."""
    mw = ctrl._main_window
    left = mw.LEFT_EDGE_CORRECTION
    top = mw.TOP_EDGE_CORRECTION
    layout_dy = preset.strip_panel_layout_dy
    chrome = preset.chrome
    row1 = preset.bottom_row1(layout_dy, top)
    row2 = preset.bottom_row2(layout_dy, top)

    video_viewport = preset.video_viewport.to_rect(left, top)
    split_viewport = preset.split_viewport.to_rect(left, top)

    # Shared chrome row: same y/height; outer edges match viewport white outline
    # (border widget is content±1; +1 more for the 1px line thickness).
    outline_outset = 2
    mv = chrome.min_view_button
    ns = chrome.next_source_button
    pb = chrome.previous_button
    nb = chrome.next_button
    row_y = mv.y + top
    row_h = mv.height
    chrome_left = video_viewport.x() - outline_outset

    # Same left edge as Minimal view (outline), not the inner viewport content.
    mw.split_directory_box.setGeometry(chrome.split_directory_box.to_rect(left, top))
    mw.split_dir_button.setGeometry(
        QRect(
            chrome_left,
            chrome.split_dir_button.y + top,
            chrome.split_dir_button.width,
            chrome.split_dir_button.height,
        )
    )

    mw.min_view_button.setGeometry(
        QRect(chrome_left, row_y, mv.width, row_h)
    )

    if chrome.video_title_center_in_viewport:
        vt_w = chrome.video_title_viewport_width
        mw.video_title.setGeometry(
            QRect(
                video_viewport.x() + (video_viewport.width() - vt_w) // 2,
                row_y,
                vt_w,
                row_h,
            )
        )
    else:
        mw.video_title.setGeometry(
            QRect(chrome.video_title.x + left, row_y, chrome.video_title.width, row_h)
        )

    # Wide enough for "Select source" and its arrow; grows to the left only
    ns_width = ns.width
    needed = getattr(mw.next_source_button, "needed_width", None)
    if callable(needed):
        ns_width = max(ns_width, needed())
    ns_x = video_viewport.x() + video_viewport.width() + outline_outset - ns_width
    mw.next_source_button.setGeometry(QRect(ns_x, row_y, ns_width, row_h))
    # In small layouts, move "Video feed" left so it doesn't touch the button
    title = mw.video_title.geometry()
    title_x, title_w = fit_left_of(
        title.x(),
        title.width(),
        limit_right=ns_x - TITLE_GAP,
        min_x=mw.min_view_button.geometry().right() + 1 + TITLE_GAP,
    )
    if (title_x, title_w) != (title.x(), title.width()):
        mw.video_title.setGeometry(QRect(title_x, title.y(), title_w, title.height()))

    ctrl._apply_video_column_layout(preset, video_viewport, row1, row2, left)

    prev_x = split_viewport.x() - outline_outset
    next_x = split_viewport.x() + split_viewport.width() + outline_outset - nb.width
    mw.previous_button.setGeometry(QRect(prev_x, row_y, pb.width, row_h))
    mw.next_button.setGeometry(QRect(next_x, row_y, nb.width, row_h))

    # Labels sit between the arrows (flush — no side gap).
    label_x = prev_x + pb.width
    label_w = max(1, next_x - label_x)
    mw.split_name_label.setGeometry(
        QRect(label_x, chrome.split_name_label.y + top, label_w, chrome.split_name_label.height)
    )
    mw.split_loop_label.setGeometry(
        QRect(label_x, chrome.split_loop_label.y + top, label_w, chrome.split_loop_label.height)
    )
    mw.previous_button.raise_()
    mw.next_button.raise_()

    ctrl._place_split_column_from_preset(split_viewport, row1, row2, preset.split_column)
    ctrl._set_video_viewport_geometry(video_viewport)
    mw.video_record_overlay.setGeometry(chrome.video_record_overlay.to_rect(left, top))

    vi = chrome.video_info
    if chrome.video_info_anchor_viewport:
        mw.video_info_overlay.setGeometry(
            QRect(
                video_viewport.x() + 10,
                vi.y + layout_dy + top,
                max(180, video_viewport.width() - 20),
                vi.height,
            )
        )
    else:
        mw.video_info_overlay.setGeometry(vi.to_rect(left, top, extra_y=layout_dy))

    strip_y = video_viewport.y() + video_viewport.height() + STRIP_GAP_BELOW_VIEWPORT_PX
    mw.video_crop_panel.setGeometry(
        QRect(
            video_viewport.x() - 1,
            strip_y,
            video_viewport.width() + 2,
            layout_dy,
        )
    )

    ctrl._set_split_viewport_geometry(split_viewport)
    split_strip_y = split_viewport.y() + split_viewport.height() + STRIP_GAP_BELOW_VIEWPORT_PX
    mw.split_override_panel.setGeometry(
        QRect(split_viewport.x(), split_strip_y, split_viewport.width(), layout_dy)
    )

    ctrl._set_nonessential_widgets_visible(True)
    ctrl._set_button_and_label_text(truncate=preset.truncate_controls)
    mw.setFixedSize(
        preset.window_width,
        (preset.window_height_base - BOTTOM_BLOCK_LIFT_PX)
        + layout_dy
        + mw.HEIGHT_CORRECTION,
    )
