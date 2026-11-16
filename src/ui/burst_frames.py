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

"""Pick which captured frames a burst keeps (no Qt, so it's easy to test)."""

from queue import Empty, Queue
from typing import Any, List, Optional, Tuple


def take_burst_frames(
    tap: Queue,
    start: float,
    end: float,
    min_gap: float,
    last_time: Optional[float],
    slots_left: int,
) -> Tuple[List[Any], Optional[float], bool]:
    """Drain ``tap`` and return the frames the burst should save.

    Args:
        tap: Queue of (perf_counter time, seq, frame) from Splitter.open_frame_tap.
        start: Burst start time; earlier frames are ignored.
        end: Burst end time; a later frame ends the burst.
        min_gap: Minimum seconds between kept frames (from the Burst FPS cap).
        last_time: Time of the last kept frame, or None.
        slots_left: How many more files the burst may write.

    Returns:
        (frames to save in order, updated last_time, whether the burst ended)
    """
    kept: List[Any] = []
    ended = False
    while True:
        try:
            frame_time, _seq, frame = tap.get_nowait()
        except Empty:
            break
        if frame_time < start:
            continue
        if frame_time > end:
            ended = True
            break
        if last_time is not None and frame_time - last_time < min_gap:
            continue
        if len(kept) >= slots_left:
            ended = True
            break
        last_time = frame_time
        kept.append(frame)
    return kept, last_time, ended
