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

"""Tests for capture reliability: replay rules and capture stats."""

import time

import numpy

from splitter.splitter import Splitter, _CaptureStats


class _Splits:
    def __init__(self, index=0, loop=1):
        self.list = []
        self.current_image_index = index
        self.current_loop = loop
        self.reset_image = None


def _splitter_with_history(n_frames=10):
    splitter = Splitter()
    for seq in range(1, n_frames + 1):
        splitter._recent_frames.append((seq, numpy.full((2, 2, 3), seq, numpy.uint8)))
    splitter._frame_seq = n_frames
    return splitter


def test_replay_returns_frames_after_trigger_when_split_advanced():
    splitter = _splitter_with_history()
    splitter.splits = _Splits(index=1)
    splitter._replay_after_seq = 7
    splitter._replay_from_key = (0, 1)
    splitter._replay_deadline = time.perf_counter() + 1
    assert [seq for seq, _ in splitter._take_replay_frames()] == [8, 9, 10]
    # Consumed: a second call returns nothing
    assert splitter._take_replay_frames() == []


def test_replay_after_next_loop_of_same_split():
    splitter = _splitter_with_history()
    splitter.splits = _Splits(index=0, loop=2)
    splitter._replay_after_seq = 9
    splitter._replay_from_key = (0, 1)
    splitter._replay_deadline = time.perf_counter() + 1
    assert [seq for seq, _ in splitter._take_replay_frames()] == [10]


def test_no_replay_after_undo_or_when_expired():
    splitter = _splitter_with_history()
    splitter.splits = _Splits(index=0)  # went back (undo / reset)
    splitter._replay_after_seq = 5
    splitter._replay_from_key = (1, 1)
    splitter._replay_deadline = time.perf_counter() + 1
    assert splitter._take_replay_frames() == []

    splitter.splits = _Splits(index=2)
    splitter._replay_after_seq = 5
    splitter._replay_from_key = (1, 1)
    splitter._replay_deadline = time.perf_counter() - 0.1  # too old
    assert splitter._take_replay_frames() == []


def test_capture_stats_reports_gaps_and_dupes_once_per_second():
    stats = _CaptureStats(0.0)
    t = 0.0
    line = None
    for i in range(70):
        t += 0.050 if i == 30 else 1 / 60  # one hitch of 50 ms
        line = stats.add(t, duplicate=(i % 2 == 0)) or line
    assert line is not None
    assert line["late"] == 1
    assert 49 < line["max_gap_ms"] < 51
    assert line["dupes"] > 20
