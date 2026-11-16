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


class _FakeCap:
    """VideoCapture stand-in that snaps requests to the modes it supports."""

    def __init__(self, modes, start):
        self.modes = modes
        self.size = start
        self._pending_w = None

    def get(self, prop):
        import cv2

        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.size[0]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.size[1]
        return 0

    def set(self, prop, value):
        import cv2

        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self._pending_w = value
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT and self._pending_w is not None:
            want = (self._pending_w, value)
            # Like many drivers: pick the supported mode closest in area
            self.size = min(
                self.modes,
                key=lambda m: abs(m[0] * m[1] - want[0] * want[1]),
            )
        return True


def test_windows_mode_selection_takes_largest_mode():
    cap = _FakeCap([(3840, 2160), (1920, 1080), (1280, 720)], start=(640, 480))
    Splitter._prefer_source_capture_resolution(cap)
    assert cap.size == (3840, 2160)


def _frame(width, height):
    frame = numpy.zeros((height, width, 3), dtype=numpy.uint8)
    frame[:, :, 0] = numpy.arange(width, dtype=numpy.uint32)[None, :] % 256
    return frame


def test_crop_follows_capture_size():
    splitter = Splitter.__new__(Splitter)
    insets = (316, 322, 0, 0)  # set at 2048x1080
    same = splitter._apply_source_crop(_frame(2048, 1080), insets, (2048, 1080))
    assert same.shape[:2] == (1080, 2048 - 316 - 322)

    # Without OBS the card gives 1920 wide: the same picture with 64 px
    # cut off each side. The crop keeps exactly the same game pixels
    out = splitter._apply_source_crop(_frame(1920, 1080), insets, (2048, 1080))
    assert out.shape[:2] == same.shape[:2]
    wide = _frame(2048, 1080)
    narrow = wide[:, 64:-64]
    assert (
        splitter._apply_source_crop(narrow, insets, (2048, 1080))
        == splitter._apply_source_crop(wide, insets, (2048, 1080))
    ).all()


def test_crop_without_reference_size_uses_pixels_as_is():
    splitter = Splitter.__new__(Splitter)
    out = splitter._apply_source_crop(_frame(1920, 1080), (10, 20, 5, 5), None)
    assert out.shape[:2] == (1070, 1890)


def test_size_change_is_logged_and_shown():
    class _Log:
        def __init__(self):
            self.events = []

        def write(self, event, **fields):
            self.events.append((event, fields))

    splitter = Splitter.__new__(Splitter)
    splitter.source_size = None
    splitter.result_text = None
    splitter._log = _Log()

    splitter._note_source_size(_frame(1920, 1080))
    assert splitter.source_size == (1920, 1080)
    assert splitter._log.events == [] and splitter.result_text is None

    splitter._note_source_size(_frame(1920, 1080))
    assert splitter._log.events == []

    splitter._note_source_size(_frame(2048, 1080))
    assert splitter.source_size == (2048, 1080)
    assert splitter._log.events == [
        ("capture_size_changed", {"old": "1920x1080", "new": "2048x1080"})
    ]
    assert splitter.result_text == "Capture size changed to 2048x1080"


def test_stats_line_includes_cpu():
    stats = _CaptureStats(0.0)
    line = None
    t = 0.0
    while line is None:
        t += 1 / 60
        line = stats.add(t, duplicate=False)
    assert line["cpu"].endswith("%")


def test_on_action_is_called_when_a_split_flag_is_set():
    class _Split:
        delay_duration = 0.0
        pause_duration = 0.0
        pause_flag = dummy_flag = False
        loops = 1

    splitter = Splitter()
    splitter.splits = _Splits(index=0)
    splitter.splits.list = [_Split(), _Split()]
    calls = []

    def on_action():
        calls.append(splitter.normal_split_action)
        splitter.splits.current_image_index = 1  # what the UI does

    splitter.on_action = on_action
    start = time.perf_counter()
    assert splitter._split() is True
    assert calls == [True]  # flag was already set when notified
    assert time.perf_counter() - start < 0.5  # didn't wait for a timeout


class _ReadCap:
    def __init__(self, results):
        self.results = list(results)
        self.released = False

    def read(self):
        value = self.results.pop(0) if self.results else None
        return value is not None, value

    def isOpened(self):
        return True

    def release(self):
        self.released = True


def test_brief_glitch_recovers_without_reopening():
    splitter = Splitter()
    frame = numpy.zeros((2, 2, 3), numpy.uint8)
    splitter._cap = _ReadCap([None, frame])
    splitter._open_capture = lambda: (_ for _ in ()).throw(AssertionError("reopened"))
    assert splitter._recover_capture() is frame


def test_dropout_reopens_the_source(monkeypatch):
    import splitter.splitter as splitter_module

    monkeypatch.setattr(splitter_module, "_RECONNECT_INTERVAL_S", 0.01)
    splitter = Splitter()
    frame = numpy.zeros((2, 2, 3), numpy.uint8)
    dead = _ReadCap([])
    splitter._cap = dead
    reopened = iter([_ReadCap([]), _ReadCap([frame])])
    splitter._open_capture = lambda: next(reopened)
    assert splitter._recover_capture() is frame
    assert dead.released
    assert splitter.result_text == "Video reconnected"


def test_gives_up_after_the_reconnect_window(monkeypatch):
    import splitter.splitter as splitter_module

    monkeypatch.setattr(splitter_module, "_RECONNECT_FOR_S", 0.1)
    monkeypatch.setattr(splitter_module, "_RECONNECT_INTERVAL_S", 0.02)
    splitter = Splitter()
    splitter._cap = _ReadCap([])
    splitter._open_capture = lambda: _ReadCap([])
    assert splitter._recover_capture() is None
    assert splitter.result_text == "Video lost"
