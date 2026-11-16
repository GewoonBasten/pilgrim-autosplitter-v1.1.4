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


def test_suggests_closer_to_split_frame(tmp_path):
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
    # Closer to the split frame than to the earlier frame (frames outside
    # the burst can't be checked)
    assert (result.target_percent - result.suggested_percent) < (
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
    # 4-point window: 40% (1.6) stays below the split frame, 60% above 95
    assert suggest_threshold(99.0, 95.0) == 97.4
    # The reported case: 95.46% split frame, 67.13% best earlier -> ~84.1%
    assert suggest_threshold(95.46, 67.13) == 84.13
    assert suggest_threshold(99.0, None) == 97.5


def test_name_with_threshold():
    assert name_with_threshold("shine.png", 98.27) == "shine_(98.27).png"
    assert name_with_threshold("shine_(95)_{d}.png", 98.5) == "shine_(98.5)_{d}.png"
    assert name_with_threshold("a_#2.5#_(90).png", 97.0) == "a_#2.5#_(97).png"


def test_apply_threshold_renames_and_updates_in_place(tmp_path):
    from types import SimpleNamespace

    import pytest

    from splitter.threshold_helper import apply_threshold

    path = tmp_path / "shine_(99.5)_{d}.png"
    path.write_bytes(b"png")
    split = SimpleNamespace(
        _path=str(path), name=path.stem, threshold=0.995, threshold_is_default=False
    )
    new_path = apply_threshold(split, 98.08)
    assert new_path.name == "shine_(98.08)_{d}.png"
    assert new_path.is_file() and not path.exists()
    assert split._path == str(new_path)
    assert split.threshold == pytest.approx(0.9808)

    other = tmp_path / "other.png"
    other.write_bytes(b"png")
    (tmp_path / "other_(97).png").write_bytes(b"taken")
    clash = SimpleNamespace(_path=str(other), name="other", threshold=0.9, threshold_is_default=True)
    with pytest.raises(FileExistsError):
        apply_threshold(clash, 97.0)
    assert clash.threshold == 0.9  # unchanged when the rename fails


def test_missed_split_suggestion_uses_same_rule():
    from datetime import datetime

    from splitter.threshold_helper import MissedSplit

    miss = MissedSplit(
        split=None,
        name="shine",
        threshold=0.995,
        peak=0.99,
        best_before_peak=0.95,
        frame=numpy.zeros((1, 1, 3), numpy.uint8),
        when=datetime.now(),
    )
    # Missed splits stay closer to the best match: 30% of the 4-point window
    assert miss.suggested_percent() == 97.8
    assert suggest_threshold(99.0, 95.0) == 97.4  # threshold helper's rule
    miss.best_before_peak = None
    assert miss.suggested_percent() == 98.25
