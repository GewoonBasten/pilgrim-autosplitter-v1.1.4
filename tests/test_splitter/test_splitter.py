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

"""Test splitter.py (thread lifecycle and matching) with a fake video source."""

import time

import numpy
import pytest

import settings
from splitter.splitter import Splitter


class _FakeCap:
    """60 fps source of flat frames; never needs a real capture device."""

    def __init__(self):
        self._next = time.perf_counter()

    def read(self):
        self._next += 1 / 60
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        return True, numpy.full((480, 640, 3), 128, numpy.uint8)

    def isOpened(self):
        return True

    def release(self):
        pass

    def get(self, prop):
        return 0

    def getBackendName(self):
        return "fake"


class _Split:
    """Minimal split image: matches the fake source's gray frames."""

    def __init__(self, value=128):
        self.image = numpy.full((240, 320, 3), value, numpy.uint8)
        self.mask = None
        self.max_dist = 255 * (320 * 240 * 3) ** 0.5
        self.threshold = 0.9
        self.below_flag = self.dummy_flag = self.pause_flag = False
        self.delay_duration = 0.0
        self.pause_duration = 0.0
        self.loops = 1
        self.stripped_name = "split"
        self._path = "split.png"


class _Splits:
    def __init__(self, splits):
        self.list = splits
        self.current_image_index = 0 if splits else None
        self.current_loop = 1
        self.reset_image = None


def _wait_until(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


# Settings the capture loop reads, so the tests don't depend on (or change)
# the user's own settings
_SETTINGS = {
    "FPS": 30,
    "ASPECT_RATIO": "4:3 (480x360)",
    "FRAME_WIDTH": 480,
    "FRAME_HEIGHT": 360,
    "SHOW_MIN_VIEW": False,
    "LAST_CAPTURE_SOURCE_INDEX": 0,
    "RECORD_CLIPS": False,
    "CAPTURE_LOG_ENABLED": False,
    "VIDEO_CROP_INSET_LEFT": 0,
    "VIDEO_CROP_INSET_RIGHT": 0,
    "VIDEO_CROP_INSET_TOP": 0,
    "VIDEO_CROP_INSET_BOTTOM": 0,
}


@pytest.fixture
def splitter(monkeypatch):
    for name, cast in (("get_int", int), ("get_str", str), ("get_bool", bool)):
        original = getattr(settings, name)
        monkeypatch.setattr(
            settings,
            name,
            lambda key, *a, _cast=cast, _orig=original: (
                _cast(_SETTINGS[key]) if key in _SETTINGS else _orig(key, *a)
            ),
        )
    original_nonneg = settings.get_int_nonneg
    monkeypatch.setattr(
        settings,
        "get_int_nonneg",
        lambda key, *a, **k: (
            int(_SETTINGS[key]) if key in _SETTINGS else original_nonneg(key, *a, **k)
        ),
    )
    monkeypatch.setattr(Splitter, "_open_capture", lambda self: _FakeCap())
    instance = Splitter()
    instance.splits = _Splits([])
    yield instance
    instance.safe_exit_all_threads()


def test_restart_without_splits_only_captures(splitter):
    splitter.restart()
    assert _wait_until(lambda: splitter.comparison_frame is not None)
    assert splitter.capture_thread.is_alive()
    assert not splitter.compare_split_thread.is_alive()


def test_restart_with_splits_starts_comparing(splitter):
    splitter.splits = _Splits([_Split(value=0), _Split(value=0)])
    splitter.restart()
    assert _wait_until(lambda: splitter.match_percent is not None)
    assert splitter.compare_split_thread.is_alive()


def test_exit_all_threads(splitter):
    splitter.splits = _Splits([_Split(value=0)])
    splitter.restart()
    assert _wait_until(lambda: splitter.compare_split_thread.is_alive())
    splitter.safe_exit_all_threads()
    assert not splitter.capture_thread.is_alive()
    assert not splitter.compare_split_thread.is_alive()
    assert splitter.comparison_frame is None
    assert splitter.preview is None


def test_toggle_suspended(splitter):
    splitter.splits = _Splits([_Split(value=0)])
    splitter.restart()
    assert _wait_until(lambda: splitter.match_percent is not None)
    splitter.toggle_suspended()
    assert not splitter.compare_split_thread.is_alive()
    splitter.toggle_suspended()
    assert _wait_until(lambda: splitter.compare_split_thread.is_alive())


def test_matching_frame_sets_split_flag(splitter):
    splitter.splits = _Splits([_Split(value=128), _Split(value=0)])
    actions = []
    splitter.on_action = lambda: actions.append(splitter.normal_split_action)
    splitter.restart()
    assert _wait_until(lambda: actions == [True])


def test_match_percent_identical_and_opposite():
    split = _Split(value=128)
    assert Splitter()._get_match_percent(split.image.copy(), split) == 1.0
    black = _Split(value=0)
    white = numpy.full((240, 320, 3), 255, numpy.uint8)
    assert Splitter()._get_match_percent(white, black) == pytest.approx(0.0)


def test_set_next_capture_index_skips_missing_devices(splitter, monkeypatch):
    import splitter.splitter as splitter_module

    class _Probe:
        def __init__(self, index, *args):
            self.index = index

        def isOpened(self):
            return self.index == 2  # devices: 0 and 2 exist, 1 doesn't

    saved = {}
    monkeypatch.setattr(splitter_module.cv2, "VideoCapture", _Probe)
    monkeypatch.setattr(settings, "set_value", lambda key, value: saved.update({key: value}))
    _SETTINGS["LAST_CAPTURE_SOURCE_INDEX"] = 0
    try:
        assert splitter.set_next_capture_index() is True
    finally:
        _SETTINGS["LAST_CAPTURE_SOURCE_INDEX"] = 0
    assert saved["LAST_CAPTURE_SOURCE_INDEX"] == 2


def test_split_by_hand_below_threshold_is_recorded_as_missed(splitter):
    from ui.split_navigation import _change_split_image

    close = _Split(value=120)  # gray 128 frames score ~96.9% against it
    close.threshold = 0.99
    splitter.splits = _Splits([close, _Split(value=0)])

    def next_split():
        splitter.splits.current_image_index = 1

    splitter.restart()
    assert _wait_until(lambda: (splitter.highest_percent or 0) > 0.9)
    _change_split_image(splitter, next_split)  # the user splits by hand
    assert _wait_until(lambda: len(splitter.missed_splits) == 1)
    miss = splitter.missed_splits[-1]
    assert miss.split is close
    assert 0.9 < miss.peak < 0.99
    assert miss.frame is not None
    assert "Missed" in (splitter.result_text or "")


def test_going_back_is_not_a_missed_split(splitter):
    from ui.split_navigation import _change_split_image

    close = _Split(value=120)
    close.threshold = 0.99
    splitter.splits = _Splits([_Split(value=0), close])
    splitter.splits.current_image_index = 1
    splitter.restart()
    assert _wait_until(lambda: (splitter.highest_percent or 0) > 0.9)

    def previous_split():
        splitter.splits.current_image_index = 0

    _change_split_image(splitter, previous_split)  # undo / previous
    time.sleep(0.2)
    assert len(splitter.missed_splits) == 0


def test_missplit_records_once_then_split_moves_on(splitter):
    from ui.split_navigation import _change_split_image

    close = _Split(value=120)
    close.threshold = 0.99
    splitter.splits = _Splits([close, _Split(value=0)])
    splitter.restart()
    assert _wait_until(lambda: (splitter.highest_percent or 0) > 0.9)

    miss = splitter.record_missed_split()  # what the Missplit hotkey does
    assert miss is not None and miss.split is close
    assert list(splitter.missed_splits) == [miss]

    def next_split():
        splitter.splits.current_image_index = 1

    _change_split_image(splitter, next_split)  # ...then it splits
    assert _wait_until(lambda: splitter.match_percent is not None)
    time.sleep(0.1)
    assert list(splitter.missed_splits) == [miss]  # not recorded twice


def test_missplit_does_nothing_when_not_looking(splitter):
    splitter.splits = _Splits([_Split(value=0)])
    assert splitter.record_missed_split() is None  # compare thread not running
