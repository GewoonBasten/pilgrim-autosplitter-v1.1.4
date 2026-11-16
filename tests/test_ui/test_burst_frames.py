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

"""Tests for burst frame selection."""

from queue import Queue

from ui.burst_frames import take_burst_frames


def _tap(times):
    tap = Queue()
    for seq, t in enumerate(times):
        tap.put((t, seq, f"frame{seq}"))
    return tap


def test_every_frame_kept_when_cap_is_above_source_rate():
    times = [1.0 + i / 60 for i in range(60)]
    frames, last, ended = take_burst_frames(_tap(times), 1.0, 2.0, 0.75 / 120, None, 500)
    assert frames == [f"frame{i}" for i in range(60)]
    assert not ended


def test_cap_halves_a_60fps_source_at_30():
    times = [1.0 + i / 60 for i in range(60)]
    frames, _, _ = take_burst_frames(_tap(times), 1.0, 2.0, 0.75 / 30, None, 500)
    assert frames == [f"frame{i}" for i in range(0, 60, 2)]


def test_frames_outside_window_and_slot_limit():
    times = [0.5, 1.0, 1.1, 1.2, 2.5]
    frames, _, ended = take_burst_frames(_tap(times), 1.0, 2.0, 0.0, None, 500)
    assert frames == ["frame1", "frame2", "frame3"] and ended  # 2.5 ends it

    frames, _, ended = take_burst_frames(_tap([1.0, 1.1, 1.2]), 1.0, 2.0, 0.0, None, 2)
    assert frames == ["frame0", "frame1"] and ended


def test_gap_is_kept_across_calls():
    frames, last, _ = take_burst_frames(_tap([1.0]), 1.0, 2.0, 0.02, None, 500)
    frames, last, _ = take_burst_frames(_tap([1.01, 1.03]), 1.0, 2.0, 0.02, last, 500)
    assert frames == ["frame1"]  # 1.01 too soon after 1.0; 1.03 kept
