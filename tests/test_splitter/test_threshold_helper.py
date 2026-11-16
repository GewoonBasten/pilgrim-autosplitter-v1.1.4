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

"""Tests for the threshold helper."""

import cv2
import numpy

from splitter.threshold_helper import (
    analyze,
    burst_frames_in,
    name_with_threshold,
    suggest_threshold,
)


def _burst(tmp_path, values):
    """Burst folder of flat frames, one gray value each."""
    folder = tmp_path / "burst"
    folder.mkdir()
    for i, value in enumerate(values):
        cv2.imwrite(str(folder / f"{i:03d}_screenshot.png"), numpy.full((240, 320, 3), value, numpy.uint8))
    return folder


def test_suggests_middle_of_safe_window(tmp_path):
    # Frames get closer to the split image (value 200) until frame 3 matches
    folder = _burst(tmp_path, [100, 150, 190, 200, 120])
    split = tmp_path / "shine_(90).png"
    cv2.imwrite(str(split), numpy.full((240, 320, 3), 200, numpy.uint8))

    frames = burst_frames_in(folder)
    result = analyze(split, frames, frames[3])
    assert result.target_index == 3
    assert round(result.target_percent, 2) == 100.0
    assert result.best_before_index == 2  # value 190 is the closest earlier frame
    assert round(result.best_before_percent, 2) == round((1 - 10 / 255) * 100, 2)
    assert result.best_before_percent < result.suggested_percent <= result.target_percent
    # More room below the split frame than above the earlier frame
    assert (result.target_percent - result.suggested_percent) > (
        result.suggested_percent - result.best_before_percent
    )
    # Later frames don't affect the suggestion
    assert result.suggested_percent == suggest_threshold(
        result.target_percent, result.best_before_percent
    )


def test_mask_limits_comparison_to_visible_pixels(tmp_path):
    # Only the left half differs between frames; the split image ignores it
    folder = tmp_path / "burst"
    folder.mkdir()
    for i, left in enumerate([0, 255]):
        frame = numpy.full((240, 320, 3), 50, numpy.uint8)
        frame[:, :160] = left
        cv2.imwrite(str(folder / f"{i:03d}.png"), frame)
    split = numpy.zeros((240, 320, 4), numpy.uint8)
    split[:, :, :3] = 50
    split[:, 160:, 3] = 255  # right half visible only
    cv2.imwrite(str(tmp_path / "s.png"), split)

    frames = burst_frames_in(folder)
    result = analyze(tmp_path / "s.png", frames, frames[1])
    assert round(result.target_percent, 2) == 100.0
    assert round(result.best_before_percent, 2) == 100.0
    assert result.suggested_percent is None  # can't tell them apart


def test_no_safe_threshold_when_earlier_frame_matches_better():
    assert suggest_threshold(97.0, 98.0) is None
    assert suggest_threshold(97.0, 97.0) is None
    # 4-point window: 55% (2.2) stays below the split frame, 45% above 95
    assert suggest_threshold(99.0, 95.0) == 96.8
    assert suggest_threshold(99.0, None) == 97.5


def test_name_with_threshold():
    assert name_with_threshold("shine.png", 98.27) == "shine_(98.27).png"
    assert name_with_threshold("shine_(95)_{d}.png", 98.5) == "shine_(98.5)_{d}.png"
    assert name_with_threshold("a_#2.5#_(90).png", 97.0) == "a_#2.5#_(97).png"
