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

"""Suggest a split image's threshold from a burst (no Qt; see ui dialog).

You pick the burst frame the split should trigger on. Every burst frame is
scored against the split image exactly like the splitter does (same resize,
same mask, same match %). The threshold must be at or below the split frame's
score (so it triggers) and above every earlier frame's score (so it doesn't
trigger early). The suggestion sits closer to the split frame than to the
earlier frames: the burst only covers a few seconds, and other moments of the
game (outside the burst) can match better than anything in it -- especially
with small masks -- so a threshold far below the split frame isn't safe. Some
room stays below the split frame for run-to-run variation.
"""

from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import re
from typing import List, Optional, Tuple

import cv2
import numpy

from settings import COMPARISON_FRAME_HEIGHT, COMPARISON_FRAME_WIDTH

_THRESHOLD_FLAG = re.compile(r"_\((.+?)\)")

# Share of the safe window kept below the split frame's score (the rest stays
# above the closest earlier frame). Under 0.5 = closer to the split frame,
# because frames outside the burst can't be checked.
ROOM_BELOW_SPLIT_FRAME = 0.4

# With no earlier frame in the burst, suggest this many points below the
# split frame's score
NO_EARLIER_FRAME_ROOM = 1.5

# Missed splits (Missplit hotkey) stay closer to the best match: that score is
# already the frame's worst case (it didn't reach the threshold), so going
# far below it only adds risk of splitting early
MISSED_ROOM_BELOW = 0.3
MISSED_NO_EARLIER_ROOM = 0.75


@dataclass
class FrameScore:
    path: Path
    percent: float  # 0-100


@dataclass
class ThresholdAnalysis:
    scores: List[FrameScore]
    target_index: int
    target_percent: float
    best_before_index: Optional[int]  # None when the split frame is first
    best_before_percent: Optional[float]
    suggested_percent: Optional[float]  # None when no safe threshold exists

    @property
    def margin(self) -> Optional[float]:
        """Points between the split frame and the best earlier frame."""
        if self.best_before_percent is None:
            return None
        return self.target_percent - self.best_before_percent


@dataclass
class MissedSplit:
    """A split marked missed (Missplit hotkey), with its best match.

    Percents are 0-1 here, like the splitter's own values.
    """

    split: object  # SplitDir._SplitImage
    name: str
    threshold: float
    peak: float
    best_before_peak: Optional[float]  # best score before the peak frame
    frame: numpy.ndarray  # the peak frame (BGR, comparison size)
    when: datetime

    def suggested_percent(self) -> Optional[float]:
        return suggest_threshold(
            self.peak * 100,
            None if self.best_before_peak is None else self.best_before_peak * 100,
            room_below=MISSED_ROOM_BELOW,
            no_earlier_room=MISSED_NO_EARLIER_ROOM,
        )


class ThresholdState:
    """A split image's file and threshold at one moment (for undo/redo)."""

    def __init__(self, split) -> None:
        self.path = Path(split._path)
        self.threshold = split.threshold
        self.is_default = split.threshold_is_default


def set_split_file(split, path, threshold: float, is_default: bool) -> Path:
    """Rename ``split``'s file to ``path`` and use ``threshold`` (0-1) now.

    Raises:
        FileExistsError: Another file already has that name.
        OSError: The rename failed.
    """
    old_path = Path(split._path)
    new_path = Path(path)
    if new_path != old_path:
        if new_path.exists():
            raise FileExistsError(f"A file named {new_path.name} already exists.")
        old_path.rename(new_path)
    use_file(split, new_path, threshold, is_default)
    return new_path


def use_file(split, path, threshold: float, is_default: bool) -> None:
    """Point ``split`` at an (already renamed) file and threshold, no renaming."""
    path = Path(path)
    split._path = str(path)
    split.name = path.stem
    split.threshold = threshold
    split.threshold_is_default = is_default
    try:
        split.last_modified = os.path.getmtime(path)
    except OSError:
        pass


def restore_threshold(split, state: ThresholdState) -> Path:
    """Put ``split`` back to an earlier ThresholdState (file name and value)."""
    return set_split_file(split, state.path, state.threshold, state.is_default)


def apply_threshold(split, percent: float) -> Path:
    """Write ``percent`` into the split image's file name and use it now.

    Renames the file (_(98.27)_ flag) and updates the loaded split image in
    place, so it takes effect immediately without reloading the splits (no
    jump back to the first split mid-run). A later reload finds the renamed
    file and reads the same threshold from its name.

    Returns:
        The new path.

    Raises:
        FileExistsError: A file with the new name already exists.
        OSError: The rename failed.
    """
    old_path = Path(split._path)
    new_path = old_path.with_name(name_with_threshold(old_path.name, percent))
    return set_split_file(split, new_path, percent / 100, False)


def load_split_template(path) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], float]:
    """Read a split image the way SplitDir does: (BGR image, mask, max_dist)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read split image: {path}")
    image = cv2.resize(
        raw,
        (COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    mask = None
    if image.shape[2] == 4:
        mask = image[:, :, 3]
        image = numpy.ascontiguousarray(image[:, :, 0:3])
        pixels = cv2.countNonZero(mask)
    else:
        pixels = COMPARISON_FRAME_WIDTH * COMPARISON_FRAME_HEIGHT
    return image, mask, math.sqrt(pixels * 3) * 255


def _read_frame(path) -> numpy.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read frame: {path}")
    if frame.shape[1] != COMPARISON_FRAME_WIDTH or frame.shape[0] != COMPARISON_FRAME_HEIGHT:
        frame = cv2.resize(
            frame,
            (COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
    return frame


def burst_frames_in(folder) -> List[Path]:
    """PNG frames in a burst folder, in capture order (file name order)."""
    return sorted(Path(folder).glob("*.png"), key=lambda p: p.name)


def analyze(split_image_path, frame_paths: List[Path], target_path) -> ThresholdAnalysis:
    """Score every frame and suggest a threshold for the chosen split frame."""
    image, mask, max_dist = load_split_template(split_image_path)
    if max_dist <= 0:
        raise ValueError("The split image is fully transparent.")
    target_path = Path(target_path)
    scores = []
    for path in frame_paths:
        dist = cv2.norm(image, _read_frame(path), cv2.NORM_L2, mask=mask)
        scores.append(FrameScore(Path(path), (1 - dist / max_dist) * 100))

    target_index = next(
        (i for i, s in enumerate(scores) if s.path.resolve() == target_path.resolve()),
        None,
    )
    if target_index is None:
        raise ValueError("The chosen split frame isn't in that burst folder.")
    target = scores[target_index].percent

    before = scores[:target_index]
    best_before_index = (
        max(range(len(before)), key=lambda i: before[i].percent) if before else None
    )
    best_before = before[best_before_index].percent if before else None

    return ThresholdAnalysis(
        scores=scores,
        target_index=target_index,
        target_percent=target,
        best_before_index=best_before_index,
        best_before_percent=best_before,
        suggested_percent=suggest_threshold(target, best_before),
    )


def suggest_threshold(
    target: float,
    best_before: Optional[float],
    room_below: float = ROOM_BELOW_SPLIT_FRAME,
    no_earlier_room: float = NO_EARLIER_FRAME_ROOM,
) -> Optional[float]:
    """Suggest a threshold in the safe window, closer to the split frame.

    ``room_below`` of the window stays below the split frame's score (for
    run-to-run variation); the rest stays above the best earlier frame.
    Rounded to 0.01.

    Returns None if no threshold can catch the split frame without also
    catching an earlier frame.
    """
    if best_before is None:
        return math.floor(max(0.0, target - no_earlier_room) * 100) / 100
    if target <= best_before:
        return None
    window = target - best_before
    suggestion = math.ceil((target - window * room_below) * 100) / 100
    if suggestion <= best_before or suggestion > target:
        return None
    return suggestion


def format_percent(percent: float) -> str:
    """98.50 -> "98.5", 98.00 -> "98", 98.27 -> "98.27"."""
    return f"{percent:.2f}".rstrip("0").rstrip(".")


def name_with_threshold(file_name: str, percent: float) -> str:
    """Return ``file_name`` with its _(threshold)_ flag set to ``percent``."""
    path = Path(file_name)
    flag = f"_({format_percent(percent)})"
    stem = path.stem
    if _THRESHOLD_FLAG.search(stem):
        stem = _THRESHOLD_FLAG.sub(lambda _m: flag, stem, count=1)
    else:
        stem = stem + flag
    return stem + path.suffix
