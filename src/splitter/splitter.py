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

"""Capture video and compare it to a template image."""

from collections import deque
from datetime import datetime
import pathlib
import platform
from queue import Full, Queue
import threading
import traceback
from typing import Callable, List, Optional, Tuple
import time

import cv2
import numpy

import settings
from settings import COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT
from splitter.capture_log import CaptureLog
from splitter.crop_scale import scale_insets, valid_size
from splitter.threshold_helper import MissedSplit
from splitter.split_dir import SplitDir


# OpenCV splits each operation across all CPU cores by default. For the small
# per-frame jobs here (color convert, crop, resize to 320x240) coordinating
# those threads costs more CPU than it saves: measured ~2x the CPU time at
# 1080p, while one thread still finishes a frame in well under 1 ms.
cv2.setNumThreads(1)

# Capture is limited to this size. Comparison happens at 320x240 and retro
# consoles output ~480p, so larger modes only cost CPU (4K: ~3x 1080p).

# When the video source stops delivering frames: quick re-reads first (brief
# glitch), then reopen the source every _RECONNECT_INTERVAL_S for up to
# _RECONNECT_FOR_S before giving up (video shows as down, as before)
_GLITCH_RETRIES = 5
_RECONNECT_FOR_S = 30.0
_RECONNECT_INTERVAL_S = 1.0

# Upper bound on the capture loop rate. read() normally blocks until the device
# has a new frame; this only prevents a busy-spin on a backend that doesn't.
_MAX_CAPTURE_LOOP_HZ = 250

# How often _capture re-reads its settings (seconds)
_SETTINGS_REFRESH_S = 0.25

# Recent comparison frames kept for replay after a split change (~1 s at 60 fps)
_RECENT_FRAME_HISTORY = 60

# Longest wait (seconds) after a match for the UI to load the next split image
_ADVANCE_WAIT_S = 1.0


class _CaptureStats:
    """Per-second capture counters for the diagnostics log."""

    def __init__(self, start: float) -> None:
        self._window_start = start
        # CPU time of the whole app (all threads, including the UI)
        self._cpu_start = time.process_time()
        self._last_frame_time: Optional[float] = None
        self._gaps: List[float] = []
        self._frames = 0
        self._dupes = 0
        self.drops = 0

    def add(self, now: float, duplicate: bool) -> Optional[dict]:
        """Count a frame; return a stats line once per second, else None."""
        if self._last_frame_time is not None:
            self._gaps.append(now - self._last_frame_time)
        self._last_frame_time = now
        self._frames += 1
        self._dupes += int(duplicate)

        elapsed = now - self._window_start
        if elapsed < 1.0:
            return None

        gaps = self._gaps
        mean_gap = sum(gaps) / len(gaps) if gaps else 0.0
        cpu_now = time.process_time()
        line = {
            # Whole app's CPU use; 100% = one CPU core fully busy
            "cpu": f"{(cpu_now - self._cpu_start) / elapsed * 100:.0f}%",
            "fps": self._frames / elapsed,
            "dupes": self._dupes,
            "max_gap_ms": max(gaps) * 1000 if gaps else 0.0,
            # A "late" frame arrived more than 1.5x the average gap after the
            # previous one, i.e. the source hitched or a frame went missing
            "late": sum(1 for gap in gaps if gap > mean_gap * 1.5),
            "drops": self.drops,
        }
        self._window_start = now
        self._cpu_start = cpu_now
        self._gaps = []
        self._frames = 0
        self._dupes = 0
        self.drops = 0
        return line


class Splitter:
    """Capture video frame-by-frame and use it to split.

    This class makes use of four threads:
    - capture_thread: Captures video frame-by-frame and feeds it in three
        dedicated queues to the other three threads for processing.
    - record_thread: When recording is enabled (see ui_controller), writes each
        frame to an .mp4 file. Saves this file on each normal and pause split
        action.
    - compare_split_thread: Compares each frame to the current split image.
        If a match is found, performs a split action.
    - compare_reset_thread: Compares each frame to the reset image, if it
        exists. If a match is found, performs a reset action.

    ui_controller is constantly accessing the public attributes of this class,
    whether or not the threads are active, which is why several of these
    attributes are set to None when their threads go down.

    Attributes:
        capture_thread (threading.Thread): Thread instance that reads and
            resizes images from a cv2.VideoCapture instance.
        changing_splits (bool): Flag set by ui_controller before telling
            self.splits to go to a new split image.
        comparison_frame (numpy.ndarray): Numpy array used to generate a
            comparison with a split image.
        delay_remaining (float): The amount of time left (in seconds) until a
            planned split occurs.
        dummy_split_action (bool): When True, tells ui_controller to perform a
            dummy split action.
        preview (tuple | None): (sequence number, BGR numpy frame) for the UI's
            video preview, already at preview_size; None while video is down.
            The UI turns it into a QPixmap on its own thread.
        preview_size (tuple | None): (width, height) in device pixels the UI
            wants for the preview; set by the UI.
        highest_percent (float): The highest match percent so far between
            a frame and a split image.
        highest_reset_percent (float): The highest match percent so far between
            a frame and the reset image, if it exists. Unlike highest_percent,
            this value only resets when the reset button / hotkey is pressed --
            it persists from split to split.
        match_percent (float): The most recent match percent between a
            frame and a split image. Can safely be used by other classes to
            check if splitter_thread is active.
        match_reset_percent (float): The most recent match percent between a
            frame and the reset image, if it exists.
        normal_split_action (bool): When True, tells ui_controller to perform a
            normal split action.
        pause_split_action (bool): When True, tells ui_controller to perform a
            pause split action.
        reset_split_action (bool): When True, tells ui_controller to perform a
            reset action.
        splits (SplitDir): The directory of split images currently in use.
        suspend_remaining (float): The amount of time left (in seconds) before
            the end of a pause after a split.
        waiting_for_split_change (bool): Indicates to ui_controller that
            _look_for_split received its changing_splits request and is waiting
            for the new split.
    """

    def __init__(self) -> None:
        """Set all flags and values needed to run the threads."""
        # capture_thread
        self.capture_thread = threading.Thread(target=self._capture)
        self._capture_thread_finished = False
        self.comparison_frame = None
        self.preview = None
        self.preview_size: Optional[Tuple[int, int]] = None
        self._preview_seq = 0
        self._cap = None
        self._capture_cfg = {}
        # Called (from splitter threads) right after a split/reset flag is set,
        # so the UI can act on it immediately instead of on its next tick
        self.on_action: Optional[Callable[[], None]] = None
        # Queues that receive every captured comparison frame (burst capture)
        self._frame_taps: List[Queue] = []
        self._log = CaptureLog()
        # Every captured comparison frame gets an increasing sequence number.
        # The last few are kept so frames that arrive while the next split
        # image is loading can be checked against it (see _take_replay_frames)
        self._frame_seq = 0
        self._recent_frames = deque(maxlen=_RECENT_FRAME_HISTORY)

        # record_thread
        self._record_queue = Queue(10)  # Number doesn't matter, should be small
        self.record_thread = threading.Thread(target=self._record)
        self._record_thread_finished = False
        self.save_recording = False
        self.continue_recording = False
        self.recording_enabled = False
        self.result_text = None
        # Raw capture size (before crop); kept across reconnects so a size
        # switch by another app is noticed
        self.source_size: Optional[Tuple[int, int]] = None

        # compare_split_thread
        self._compare_split_queue = Queue(10)
        self.compare_split_thread = threading.Thread(target=self._compare_split)
        self._compare_split_thread_finished = False
        self.splits = SplitDir()
        self.match_percent = None
        self.highest_percent = None
        self._highest_percent_frame = None
        self._highest_percent_value = 0.0
        self._highest_peak_lock = threading.Lock()
        self.split_delay_remaining = None
        self.reset_delay_remaining = None
        self.suspend_remaining = None
        self.suspend_display_highest = None
        self.suspend_display_threshold = None
        # Highest match of the last split that happened, and (after the final
        # split of a run) that value kept for the UI until comparing restarts
        self.last_match_highest = None
        self.final_split_display = None
        self.pause_split_action = False
        self.dummy_split_action = False
        self.normal_split_action = False
        self.changing_splits = False
        self.waiting_for_split_change = False
        self._match_seq = 0
        # Splits marked missed with the Missplit hotkey, newest last
        self.missed_splits = deque(maxlen=10)
        self._best_before_peak: Optional[float] = None
        self._attempt_frames = 0
        self._replay_after_seq = None
        self._replay_from_key = None
        self._replay_deadline = 0.0

        # compare_reset_thread
        self._compare_reset_queue = Queue(10)
        self.compare_reset_thread = threading.Thread(target=self._compare_reset)
        self._compare_reset_thread_finished = False
        self.match_reset_percent = None
        self.highest_reset_percent = None
        self.reset_split_action = False

    ##################
    #                #
    # Public Methods #
    #                #
    ##################

    def restart(self) -> None:
        """Start capture_thread and try to start the other threads, killing all
        other instances of those threads first.
        """
        self._restart_capture_thread()

        if len(self.splits.list) > 0:
            self.restart_record_thread()
            self.restart_compare_split_thread()

            if self.splits.reset_image is not None:
                self.restart_compare_reset_thread()

    def safe_exit_all_threads(self) -> None:
        """Safely kill capture_thread.

        The logic at end of _capture ensures this kills all other threads too.
        """
        self._capture_thread_finished = True
        if self.capture_thread.is_alive():
            self.capture_thread.join()

    def restart_record_thread(self) -> None:
        """Safely start record_thread (killing all other instances first)."""
        self.safe_exit_record_thread()

        self._record_queue = Queue(10)  # Clear queue of old images
        self._record_thread_finished = False

        # Re-instantiate and start thread
        self.record_thread = threading.Thread(target=self._record)
        self.record_thread.daemon = True
        self.record_thread.start()

    def restart_compare_split_thread(self) -> None:
        """Safely start compare_split_thread (killing all other instances
        first).
        """
        self.safe_exit_compare_split_thread()
        self.final_split_display = None  # reset / undo: comparing again

        self._compare_split_queue = Queue(10)  # Clear queue
        self._compare_split_thread_finished = False

        # Re-instantiate and start thread
        self.compare_split_thread = threading.Thread(target=self._compare_split)
        self.compare_split_thread.daemon = True
        self.compare_split_thread.start()

    def restart_compare_reset_thread(self) -> None:
        """Safely start compare_reset_thread (killing all other instances
        first).
        """
        self.safe_exit_compare_reset_thread()

        self._compare_reset_queue = Queue(10)  # Clear queue
        self._compare_reset_thread_finished = False

        # Re-instantiate and start thread
        self.compare_reset_thread = threading.Thread(target=self._compare_reset)
        self.compare_reset_thread.daemon = True
        self.compare_reset_thread.start()

    def safe_exit_record_thread(self) -> None:
        """Safely kill record_thread.

        Put None into the queue so that get() doesn't block indefinitely in the
        loop if the queue is empty.
        """
        if self.record_thread.is_alive():
            self._record_thread_finished = True
            try:
                self._record_queue.put_nowait(None)
            except Full:
                pass
            self.record_thread.join()

    def safe_exit_compare_split_thread(self) -> None:
        """Safely kill compare_split_thread.

        Put None into the queue so that get() doesn't block indefinitely in the
        loop.
        """
        if self.compare_split_thread.is_alive():
            self._compare_split_thread_finished = True
            try:
                self._compare_split_queue.put_nowait(None)
            except Full:
                pass
            self.compare_split_thread.join()

    def safe_exit_compare_reset_thread(self) -> None:
        """Safely kill compare_reset_thread.

        Put None into the queue so that get() doesn't block indefinitely in the
        loop.
        """
        if self.compare_reset_thread.is_alive():
            self._compare_reset_thread_finished = True
            try:
                self._compare_reset_queue.put_nowait(None)
            except Full:
                pass
            self.compare_reset_thread.join()

    def set_next_capture_index(self) -> bool:
        """Try to find the next valid cv2 capture index, if it exists.

        cv2 capture indexes can be separated by invalid indexes (for example, 0
        and 2 could be valid indexes but not 1). To account for this, this
        method tries 3 invalid indexes before returning to index 0.

        Saves the new index to settings, has no return value.

        Returns:
            bool: True if a new source was found.
        """
        source = settings.get_int("LAST_CAPTURE_SOURCE_INDEX") + 1
        found_valid_source = False
        tries = 0

        while tries < 3:
            if platform.system() == "Windows":
                # Using CAP_DSHOW greatly boosts performance on Windows.
                # It can break things on other platforms.
                test_cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            else:
                test_cap = cv2.VideoCapture(source)
            if test_cap.isOpened():
                found_valid_source = True
                break
            else:
                source += 1
                tries += 1

        if not found_valid_source:
            source = 0  # Give up, go back to first possible index

        settings.set_value("LAST_CAPTURE_SOURCE_INDEX", source)

        return found_valid_source

    def get_highest_similarity_snapshot(
        self,
    ) -> Tuple[Optional[numpy.ndarray], float, float, str]:
        """Copy of the peak comparison frame for the current split attempt.

        Returns:
            Tuple of (BGR frame or None, peak match 0–1, threshold 0–1, split
            stripped name). Falls back to ``comparison_frame`` when no peak
            frame has been stored yet this attempt.
        """
        with self._highest_peak_lock:
            frame = (
                self._highest_percent_frame.copy()
                if self._highest_percent_frame is not None
                else None
            )
            # Use the value stored with the frame. ``highest_percent`` is cleared
            # to None when a match ends the compare loop, which used to make
            # Snap Peak report High: 0% even though the peak frame was kept.
            peak = float(self._highest_percent_value)

        if frame is None and self.comparison_frame is not None:
            frame = self.comparison_frame.copy()
            if self.match_percent is not None:
                peak = float(self.match_percent)
            elif self.suspend_display_highest is not None:
                peak = float(self.suspend_display_highest)

        index = self.splits.current_image_index
        if index is None or index >= len(self.splits.list):
            return frame, peak, 0.0, "split"

        split = self.splits.list[index]
        return frame, peak, float(split.threshold), split.stripped_name

    def open_frame_tap(self) -> Queue:
        """Receive every captured frame as (perf_counter time, seq, frame).

        Used by burst capture so it saves each frame the device delivers
        instead of sampling ``comparison_frame`` on a UI timer (which can grab
        one frame twice and skip the next). Close with ``close_frame_tap``.
        Frames are never modified after capture, so no copy is needed.
        """
        tap: Queue = Queue()
        self._frame_taps = self._frame_taps + [tap]
        return tap

    def close_frame_tap(self, tap: Queue) -> None:
        self._frame_taps = [t for t in self._frame_taps if t is not tap]

    def toggle_suspended(self) -> None:
        """Stop the compare threads, then start them if the splitter was
        suspended and there are splits.

        Use self.match_percent, since it will never be None if
        compare_split_thread is alive AND not suspended, which is the condition
        we're looking for.
        """
        current_match_percent = self.match_percent

        self.safe_exit_compare_split_thread()
        self.safe_exit_compare_reset_thread()

        if current_match_percent is None and len(self.splits.list) > 0:
            self.restart_compare_split_thread()
            if self.splits.reset_image is not None:
                self.restart_compare_reset_thread()

    ##################################
    #                                #
    # Private capture_thread Methods #
    #                                #
    ##################################

    def _restart_capture_thread(self) -> None:
        """Safely start capture_thread (killing all other instances first)."""
        self.safe_exit_all_threads()

        self._cap = self._open_capture()
        self._capture_thread_finished = False
        self.capture_thread = threading.Thread(target=self._capture)
        self.capture_thread.daemon = True
        self.capture_thread.start()

    def _open_capture(self) -> cv2.VideoCapture:
        """Open and configure a cv2 VideoCapture.

        Set CAP_PROP_BUFFERSIZE to 1 to reduce stuttering.

        On Windows, prefer the largest device mode instead of the DirectShow
        default media type — OBS Virtual Camera often defaults to a small pin
        even when the canvas is 1080p. Never request the comparison size
        (320x240); that forces a real low-res device mode. Other platforms
        keep whatever size the source delivers. Software downscale to
        comparison/UI size happens in _capture, and the crop follows the
        capture size (see splitter.crop_scale).

        Returns:
            cv2.VideoCapture: The initialized and configured VideoCapture.
        """
        if platform.system() == "Windows":
            # Using CAP_DSHOW greatly boosts performance on Windows.
            # It can break things on other platforms.
            cap = cv2.VideoCapture(
                settings.get_int("LAST_CAPTURE_SOURCE_INDEX"), cv2.CAP_DSHOW
            )
            self._prefer_source_capture_resolution(cap)
        else:
            # Take the source as it comes: on macOS the capture card is shared
            # with OBS, and asking for another format would switch OBS too
            cap = cv2.VideoCapture(settings.get_int("LAST_CAPTURE_SOURCE_INDEX"))

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _prefer_source_capture_resolution(cap: cv2.VideoCapture) -> None:
        """Select the largest resolution mode the capture device will honor.

        Leaving size unset uses the driver's default format list entry, which
        is not always the OBS canvas / source size for Virtual Camera.
        """
        try:
            best_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            best_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        except Exception:
            return

        best_area = max(0, best_w) * max(0, best_h)
        # High → low, including oversized values that many drivers clamp to max.
        for width, height in (
            (4096, 2160),
            (2560, 1440),
            (1920, 1080),
            (1280, 720),
            (960, 540),
            (854, 480),
            (640, 480),
            (640, 360),
        ):
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            except Exception:
                continue
            area = got_w * got_h
            if area > best_area:
                best_area = area
                best_w, best_h = got_w, got_h

        if best_w > 0 and best_h > 0:
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, best_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, best_h)
            except Exception:
                pass

    def _capture(self) -> None:
        """Run the capture loop, and always clean up after it.

        If the loop ever raises, the other splitter threads are still stopped
        and the UI sees the video as down, instead of comparing against a
        capture that silently died.
        """
        try:
            self._capture_frames()
        except Exception as exc:
            traceback.print_exc()
            self._log.write("capture_crashed", error=repr(exc))
            self.result_text = "Video stopped (error)"
        finally:
            self._capture_thread_finished = True
            try:
                self._cap.release()
            except Exception:
                pass

            # Setting these to None tells ui_controller the capture isn't active
            self.comparison_frame = None
            self.preview = None

            # Kill all other splitter threads if capture goes down
            self.safe_exit_record_thread()
            self.safe_exit_compare_split_thread()
            self.safe_exit_compare_reset_thread()

    def _capture_frames(self) -> None:
        """Read every frame from the capture source, resize it, and expose it
        to the other three threads in dedicated queues.

        Every frame the device delivers is compared. ``cv2.VideoCapture.read``
        blocks until the device has a new frame, so the device's own frame rate
        paces this loop. (Older versions slept to Settings ▸ FPS between reads;
        with a one-frame capture buffer that silently dropped every frame that
        arrived during the sleep, so a split frame shown for one source frame
        could be missed.) Settings ▸ FPS now only throttles the work nobody
        needs at full rate: the UI preview pixmap and clip recording.

        self.comparison_frame is always the comparison size (normally 320x240),
        made with cv2.INTER_LINEAR, unchanged from the original so existing
        split images keep matching. The preview frame is resized once, here,
        to the exact size the UI shows it at (preview_size), and handed over
        as a plain array; the UI makes the QPixmap on its own thread (Qt pixmaps
        aren't meant to be created on other threads).

        Settings used here are re-read every _SETTINGS_REFRESH_S seconds
        instead of on every frame.

        This method continues indefinitely until self._capture_thread_finished
        is set to True.
        """
        self._refresh_capture_settings()
        last_refresh = time.perf_counter()
        next_output_time = last_refresh
        min_loop = 1 / _MAX_CAPTURE_LOOP_HZ
        stats = _CaptureStats(last_refresh)
        previous_comparison = None
        self._log_capture_opened()

        while not self._capture_thread_finished:
            loop_start = time.perf_counter()

            frame = self._cap.read()[1]
            if frame is None:
                # Source hiccup (USB, OBS restart...): try to get it back so
                # splitting continues; splits and compare threads stay as is
                frame = self._recover_capture()
                if frame is None:  # Video feed is really down, kill the thread
                    if not self._capture_thread_finished:
                        self._log.write(
                            "capture_stopped", reason="device returned no frame"
                        )
                    self._capture_thread_finished = True
                    break
                self._log_capture_opened()
            now = time.perf_counter()

            if now - last_refresh >= _SETTINGS_REFRESH_S:
                self._refresh_capture_settings()
                last_refresh = now
            cfg = self._capture_cfg

            self._note_source_size(frame)
            frame = self._apply_source_crop(frame, cfg["crop"], cfg["crop_ref"])
            comparison = cv2.resize(
                frame, cfg["comparison_size"], interpolation=cv2.INTER_LINEAR
            )

            self._frame_seq += 1
            seq = self._frame_seq
            self.comparison_frame = comparison
            self._recent_frames.append((seq, comparison))
            for tap in self._frame_taps:
                tap.put((now, seq, comparison))

            # Comparison queues get every frame
            try:
                self._compare_split_queue.put_nowait((seq, comparison))
            except Full:
                # Only count drops while actively looking for a split (the
                # queue is expected to fill during delays and pauses)
                if self.match_percent is not None:
                    stats.drops += 1
            try:
                self._compare_reset_queue.put_nowait(comparison)
            except Full:
                pass

            # Preview + recording run at Settings ▸ FPS
            interval = cfg["interval"]
            if now >= next_output_time - interval * 0.25:
                next_output_time = max(next_output_time + interval, now - interval)

                if not cfg["min_view"]:
                    size = self.preview_size or cfg["frame_size"]
                    preview_frame = cv2.resize(
                        frame, size, interpolation=cv2.INTER_LINEAR
                    )
                    self._preview_seq += 1
                    self.preview = (self._preview_seq, preview_frame)
                elif self.preview is None:
                    # Video is up (min view shows no preview)
                    self.preview = (0, comparison)

                try:
                    self._record_queue.put_nowait(comparison)
                except Full:
                    pass

            # Diagnostics
            duplicate = (
                previous_comparison is not None
                and previous_comparison.shape == comparison.shape
                and cv2.norm(previous_comparison, comparison, cv2.NORM_L1) == 0
            )
            previous_comparison = comparison
            line = stats.add(now, duplicate)
            if line is not None:
                self._log.write("stats", **line)

            # Guard against a busy-spin on backends whose read() doesn't block
            elapsed = time.perf_counter() - loop_start
            if elapsed < min_loop:
                time.sleep(min_loop - elapsed)

    def _recover_capture(self) -> Optional[numpy.ndarray]:
        """Try to get frames again after read() failed.

        Returns:
            The first frame once video is back, or None if it stays down for
            _RECONNECT_FOR_S seconds or the thread is being stopped.
        """
        for _ in range(_GLITCH_RETRIES):
            if self._sleep_unless_stopped(0.05):
                return None
            frame = self._cap.read()[1]
            if frame is not None:
                return frame

        self._log.write("capture_lost", action="reconnecting")
        self.result_text = "Video lost, reconnecting..."
        deadline = time.perf_counter() + _RECONNECT_FOR_S
        attempts = 0
        while time.perf_counter() < deadline:
            attempts += 1
            try:
                self._cap.release()
            except Exception:
                pass
            try:
                self._cap = self._open_capture()
                frame = self._cap.read()[1] if self._cap.isOpened() else None
            except Exception:
                frame = None
            if frame is not None:
                self._log.write("capture_reconnected", attempts=attempts)
                self.result_text = "Video reconnected"
                return frame
            if self._sleep_unless_stopped(_RECONNECT_INTERVAL_S):
                return None

        self._log.write("capture_reconnect_failed", attempts=attempts)
        self.result_text = "Video lost"
        return None

    def _sleep_unless_stopped(self, seconds: float) -> bool:
        """Sleep in small steps; return True if the capture thread was stopped."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if self._capture_thread_finished:
                return True
            time.sleep(min(0.05, max(0.0, end - time.perf_counter())))
        return self._capture_thread_finished

    def _refresh_capture_settings(self) -> None:
        """Snapshot the settings _capture needs (re-read periodically)."""
        fps = max(1, settings.get_int("FPS"))
        small_aspect = settings.get_str("ASPECT_RATIO") == "4:3 (320x240)"
        frame_size = (settings.get_int("FRAME_WIDTH"), settings.get_int("FRAME_HEIGHT"))
        self._capture_cfg = {
            "interval": 1 / fps,
            "frame_size": frame_size,
            # In the 320x240 view the comparison frame doubles as the preview
            "comparison_size": (
                frame_size
                if small_aspect
                else (COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT)
            ),
            "min_view": settings.get_bool("SHOW_MIN_VIEW"),
            "crop": self._read_crop_insets(),
            "crop_ref": self._read_crop_ref_size(),
        }

    @staticmethod
    def _read_crop_insets() -> Tuple[int, int, int, int]:
        """Return (left, right, top, bottom) crop insets from settings."""
        return (
            settings.get_int_nonneg("VIDEO_CROP_INSET_LEFT"),
            settings.get_int_nonneg("VIDEO_CROP_INSET_RIGHT"),
            settings.get_int_nonneg("VIDEO_CROP_INSET_TOP"),
            settings.get_int_nonneg("VIDEO_CROP_INSET_BOTTOM"),
        )

    @staticmethod
    def _read_crop_ref_size() -> Optional[Tuple[int, int]]:
        """Capture size the crop insets were set at, or None when unknown."""
        return valid_size(
            (
                settings.get_int_nonneg("VIDEO_CROP_REF_WIDTH"),
                settings.get_int_nonneg("VIDEO_CROP_REF_HEIGHT"),
            )
        )

    def _note_source_size(self, frame: numpy.ndarray) -> None:
        """Track the raw capture size; log and show a message when it changes.

        On macOS another app (OBS) can switch the capture card's format while
        we're reading it. The crop follows the new size, but the user should
        know it happened.
        """
        try:
            size = (int(frame.shape[1]), int(frame.shape[0]))
        except Exception:
            return
        previous = self.source_size
        if size == previous:
            return
        self.source_size = size
        if previous is not None:
            self._log.write(
                "capture_size_changed",
                old=f"{previous[0]}x{previous[1]}",
                new=f"{size[0]}x{size[1]}",
            )
            self.result_text = f"Capture size changed to {size[0]}x{size[1]}"

    def _log_capture_opened(self) -> None:
        """Log what the device actually delivers (size, format, reported fps)."""
        try:
            cap = self._cap
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
            fourcc = fourcc if fourcc.strip("\x00").isprintable() else str(fourcc_int)
            try:
                backend = cap.getBackendName()
            except Exception:
                backend = "unknown"
            self._log.write(
                "capture_opened",
                os=platform.system(),
                backend=backend,
                source_index=settings.get_int("LAST_CAPTURE_SOURCE_INDEX"),
                size=f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
                reported_fps=float(cap.get(cv2.CAP_PROP_FPS) or 0),
                fourcc=fourcc.strip("\x00") or "?",
                ui_fps=settings.get_int("FPS"),
            )
        except Exception:
            pass

    def _apply_source_crop(
        self,
        frame: numpy.ndarray,
        insets: Optional[Tuple[int, int, int, int]] = None,
        ref_size: Optional[Tuple[int, int]] = None,
    ) -> numpy.ndarray:
        """Trim pixels from each capture edge before resize/compare.

        Stored settings are insets from left, right, top, and bottom. When all
        are zero, the frame is unchanged. Invalid combinations fall back to
        the full frame so capture never crashes.

        Args:
            frame: BGR image from VideoCapture.
            insets: (left, right, top, bottom); read from settings when None.
            ref_size: Capture size the insets were set at. When the frame has
                another size, the insets are mapped onto it, so the same part of
                the picture is cut off. None means use them as is.

        Returns:
            Cropped frame, or the original frame when crop is off or unsafe.
        """
        try:
            if frame is None or getattr(frame, "size", 0) == 0:
                return frame
            if frame.ndim < 2:
                return frame

            fh, fw = int(frame.shape[0]), int(frame.shape[1])
            if fh < 2 or fw < 2:
                return frame

            if insets is None:
                insets = self._read_crop_insets()
            if sum(insets) == 0:
                return frame
            left, right, top, bottom = scale_insets(insets, ref_size, (fw, fh))

            if left + right + top + bottom == 0:
                return frame

            left = min(left, fw - 1)
            right = min(right, fw - 1)
            top = min(top, fh - 1)
            bottom = min(bottom, fh - 1)

            if left + right >= fw or top + bottom >= fh:
                return frame

            w = fw - left - right
            h = fh - top - bottom
            if w < 1 or h < 1:
                return frame

            out = frame[top : top + h, left : left + w]
            if getattr(out, "size", 0) == 0:
                return frame
            return out
        except Exception:
            return frame

    #################################
    #                               #
    # Private record_thread Methods #
    #                               #
    #################################

    def _record(self) -> None:
        """Record and save clips of each completed split."""
        # Wait for recording to become enabled
        while not (self.recording_enabled and settings.get_bool("RECORD_CLIPS")):
            time.sleep(0.01)
            if self._record_thread_finished:
                return

        fps = settings.get_int("FPS")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        recordings_dir = settings.get_str("LAST_RECORD_DIR")
        timestamp = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        output_path = f"{recordings_dir}/{timestamp}.mp4"
        output = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT),
        )

        # Get rid of (potentially very old) images
        self._record_queue = Queue(10)

        # Record each frame
        while not self._record_thread_finished:

            # Delete + restart recording if:
            # Recording isn't enabled anymore
            # FPS has changed (messes with saving)
            # Output path has changed
            if (
                not (self.recording_enabled and settings.get_bool("RECORD_CLIPS"))
                or fps != settings.get_int("FPS")
                or recordings_dir != settings.get_str("LAST_RECORD_DIR")
            ):
                self._delete_video(output_path)
                return self._record()

            # Save the frame
            frame = self._record_queue.get()
            if frame is not None:
                output.write(frame)

        # Broken loop caused by normal or pause split / split hotkey on
        # non-dummy split (end recording, don't delete)
        if self.save_recording:
            self.save_recording = False
            self._rename_video(output_path)
            self.result_text = "Split recording saved!"

        # Broken loop caused by any other split image change, program closing,
        # or anything else (end recording, delete video) except dummy split
        else:
            self._delete_video(output_path)

    def _delete_video(self, video_path: str) -> None:
        """Delete the video file at video_path.

        No error is thrown if the video file doesn't exist.

        Args:
            video_path (str): Path to the video.
        """
        video = pathlib.Path(video_path)
        video.unlink(missing_ok=True)

    def _rename_video(self, current_path: str) -> None:
        """Place simplified name of split image into the recording name.

        We don't put the simplified name into output_path in the first instance
        because it might not be the name of the actual last split (e.g. if
        dummy splits are used). The idea is for the clip name to be the same as
        the name of the actual split name.

        Args:
            output_path (str): The current name of the video.
        """
        # Get simplified name of current split
        current_index = self.splits.current_image_index
        current_split_image = self.splits.list[current_index]
        stripped_name = current_split_image.stripped_name

        # Get timestamp from temporary video name
        video = pathlib.Path(current_path)
        timestamp = video.stem

        # Get loop and total loops of current split
        loop = self.splits.current_loop
        total_loops = current_split_image.loops

        # Get new video name
        if total_loops == 1:
            new_name = f"{stripped_name}-{timestamp}.mp4"
        else:
            new_name = f"{stripped_name}-loop_{loop}-{timestamp}.mp4"

        # Rename video
        video.rename(pathlib.Path(video.parent, new_name))

    ########################################
    #                                      #
    # Private compare_split_thread Methods #
    #                                      #
    ########################################

    def _compare_split(self) -> None:
        """Look for matches for each split image, splitting when matches are
        found, and quitting on the last split or when the thread is killed.
        """
        while self._look_for_split() and self._split():
            continue

    def _look_for_split(self) -> bool:
        """Compare each frame from _capture with the current split image.

        The block beginning with "if self.changing_split" is used to let the
        ui_controller pause and restart this method without killing the thread.
        Changing the split image while this method is running is probably
        thread-safe, but it can lead to odd side effects if the flags at the
        top aren't reset.

        The following flags are used to determine when to return a value:
            match_found: False until one of three conditions is met--
                1) The split image's below_flag is False, and
                    match_percent >= threshold_percent
                2) above_split_threshold is True and match_percent
                    < threshold_percent
                3) Either of the above is satisfied for the reset image
            above_split_threshold: False until the split image's below_flag
                is True, and match_percent >= threshold_percent

        Returns:
            bool: True if a match was found, False otherwise.
        """
        above_split_threshold = False
        match_found = False
        self.match_percent = 0
        self.highest_percent = 0
        self._best_before_peak = None
        self._attempt_frames = 0
        with self._highest_peak_lock:
            self._highest_percent_frame = None
            self._highest_percent_value = 0.0
        self._compare_split_queue = Queue(10)  # Get rid of old images

        # Frames that arrived after the previous split while this split image
        # was loading. Without this they'd be compared to the old image (or
        # discarded), so a split right after another split could be missed.
        replay = self._take_replay_frames()
        last_seq = 0
        frames_compared = 0
        matched_in_replay = False
        for seq, frame in replay:
            last_seq = seq
            frames_compared += 1
            match_found, above_split_threshold = self._compare_with_split_image(
                frame, above_split_threshold
            )
            if match_found:
                matched_in_replay = True
                break
        if replay:
            self._log.write(
                "replay",
                split=self._current_split_name(),
                frames=len(replay),
                matched="yes" if matched_in_replay else "no",
            )

        while not match_found and not self._compare_split_thread_finished:

            # Restart if the current split image is changed mid-run
            if self.changing_splits:
                if frames_compared > 0:
                    self._log_split_attempt("left_without_match", frames_compared)
                self.waiting_for_split_change = True
                while self.changing_splits:
                    time.sleep(0.005)
                self.waiting_for_split_change = False
                return self._look_for_split()

            # Get current image
            item = self._compare_split_queue.get()
            if item is None:
                continue
            seq, frame = item
            if seq <= last_seq:  # Already checked during replay
                continue
            last_seq = seq
            frames_compared += 1

            # Check image against split image
            match_found, above_split_threshold = self._compare_with_split_image(
                frame, above_split_threshold
            )

        if match_found:
            self._match_seq = last_seq
            self.last_match_highest = self.highest_percent
            # The run's last split: keep its value for the UI, whichever way
            # the split is sent (hotkey, LiveSplit, or without a hotkey)
            self.final_split_display = (
                self.highest_percent if self._at_last_split() else None
            )
            if self.final_split_display is not None:
                self._log.write(
                    "final_split_value_kept",
                    highest=self._log.pct(self.final_split_display),
                )
            self._log_split_attempt(
                "match",
                frames_compared,
                in_replay="yes" if matched_in_replay else "no",
            )
            idx = self.splits.current_image_index
            if idx is not None and self.splits.list[idx].pause_duration > 0:
                self.suspend_display_highest = self.highest_percent
                self.suspend_display_threshold = self.splits.list[idx].threshold
            else:
                self.suspend_display_highest = None
                self.suspend_display_threshold = None

        # Tell the ui_controller not to display match percents
        self.match_percent = None
        self.highest_percent = None

        return match_found

    def _notify_action(self) -> None:
        """Tell the UI a split/reset flag was just set (never raises)."""
        callback = self.on_action
        if callback is None:
            return
        try:
            callback()
        except Exception:
            pass  # The UI tick still picks the flag up

    def _take_replay_frames(self) -> List[Tuple[int, numpy.ndarray]]:
        """Return frames to check against the split image that just loaded.

        _split records which frame triggered the previous split. If the split
        image has since moved forward (next image or next loop) and that
        happened recently, return the frames captured after the trigger, in
        order. Undo, reset, or a stale request returns nothing, so an image is
        never re-checked against frames from before it was current.

        Returns:
            List of (sequence number, comparison frame).
        """
        after_seq = self._replay_after_seq
        from_key = self._replay_from_key
        deadline = self._replay_deadline
        self._replay_after_seq = None
        self._replay_from_key = None

        if after_seq is None or from_key is None:
            return []
        if time.perf_counter() > deadline:
            return []
        index = self.splits.current_image_index
        if index is None or (index, self.splits.current_loop) <= from_key:
            return []

        for _ in range(3):
            try:
                history = list(self._recent_frames)
                break
            except RuntimeError:  # deque changed size mid-copy; try again
                continue
        else:
            return []
        return [(seq, frame) for seq, frame in history if seq > after_seq]

    def _at_last_split(self) -> bool:
        """True on the last split image's last loop."""
        splits = self.splits
        index = splits.current_image_index
        if index is None or not splits.list:
            return False
        return (
            index == len(splits.list) - 1
            and splits.current_loop == splits.list[index].loops
        )

    def _wait_for_split_advance(self, key: Tuple[int, int]) -> None:
        """After a match, wait until the UI loads the next split image.

        Previously the thread went straight back to comparing frames against
        the image that just matched, so it could match the same image again
        (double split) while frames meant for the next image were lost. The
        frames captured meanwhile are replayed by _look_for_split.

        Args:
            key: (index, loop) of the split that matched.
        """
        start_time = time.perf_counter()
        while (
            time.perf_counter() - start_time < _ADVANCE_WAIT_S
            and not self._compare_split_thread_finished
        ):
            index = self.splits.current_image_index
            if (index, self.splits.current_loop) != key or self.changing_splits:
                return
            time.sleep(0.001)
        if not self._compare_split_thread_finished:
            self._log.write("advance_wait_timeout", split=self._current_split_name())

    def record_missed_split(self) -> Optional[MissedSplit]:
        """Record the current attempt as missed (Missplit hotkey).

        Call right before splitting by hand. Returns the record (also kept in
        missed_splits), or None if no split image is being looked for or no
        frame has been compared yet.
        """
        if self.match_percent is None:
            return None
        missed = self._missed_split_record()
        if missed is not None:
            self._remember_missed_split(missed)
        return missed

    def _missed_split_record(self) -> Optional[MissedSplit]:
        """Snapshot this attempt's best match and the frame that scored it."""
        index = self.splits.current_image_index
        if index is None or index >= len(self.splits.list):
            return None
        split = self.splits.list[index]
        peak = self.highest_percent
        if peak is None or peak <= 0:
            return None
        with self._highest_peak_lock:
            frame = self._highest_percent_frame
            frame = frame.copy() if frame is not None else None
        if frame is None:
            return None
        return MissedSplit(
            split=split,
            name=split.stripped_name,
            threshold=float(split.threshold),
            peak=float(peak),
            best_before_peak=self._best_before_peak,
            frame=frame,
            when=datetime.now(),
        )

    def _remember_missed_split(self, missed: MissedSplit) -> None:
        """Keep the newest miss per split image and show a short notice."""
        path = getattr(missed.split, "_path", None)
        for old in [m for m in self.missed_splits if getattr(m.split, "_path", None) == path]:
            self.missed_splits.remove(old)
        self.missed_splits.append(missed)
        self.result_text = (
            f'Missed "{missed.name}": best {missed.peak * 100:.2f}% '
            f"(threshold {missed.threshold * 100:.2f}%)"
        )
        self._log.write(
            "missed_split",
            split=missed.name,
            peak=CaptureLog.pct(missed.peak),
            threshold=CaptureLog.pct(missed.threshold),
            best_before_peak=CaptureLog.pct(missed.best_before_peak),
        )

    def _current_split_name(self) -> str:
        index = self.splits.current_image_index
        if index is None or index >= len(self.splits.list):
            return "?"
        return self.splits.list[index].stripped_name

    def _log_split_attempt(self, event: str, frames_compared: int, **extra) -> None:
        """Log the outcome of looking for one split image."""
        index = self.splits.current_image_index
        if index is None or index >= len(self.splits.list):
            return
        split = self.splits.list[index]
        self._log.write(
            event,
            split=split.stripped_name,
            index=index,
            loop=self.splits.current_loop,
            peak=CaptureLog.pct(self.highest_percent),
            threshold=CaptureLog.pct(split.threshold),
            frames=frames_compared,
            **extra,
        )

    def _compare_with_split_image(
        self, frame: numpy.ndarray, above_split_threshold: bool
    ) -> Tuple[bool, bool]:
        """Check if a frame matches the split image.

        First, check the match percentage between the frame and the image. If
        it's a match, return True unless the image is a {b} image. In that case,
        wait until the match percent falls back beneath the threshold.

        Args:
            frame (numpy.ndarray): The sample frame for comparison.
            above_split_threshold (bool): Whether the threshold has previously
                been met (used to execute {b} flags).

        Returns:
            Tuple[bool, bool]: match_found and above_split_threshold,
                respectively. If match_found is True, the image is a match. If
                above_split_threshold is a match, the image is a match, but we
                wait until frames fall below the matching threshold before
                returning true for match_found (this is a {b} flag scenario).
        """
        # Set match and highest percents
        self.match_percent = self._get_match_percent(
            frame, self.splits.list[self.splits.current_image_index]
        )
        self._attempt_frames += 1
        if self.match_percent > self.highest_percent:
            # Best score among frames before this new peak (for the Missed
            # split threshold suggestion)
            if self._attempt_frames > 1:
                self._best_before_peak = self.highest_percent
            self.highest_percent = self.match_percent
            with self._highest_peak_lock:
                self._highest_percent_frame = frame.copy()
                self._highest_percent_value = float(self.match_percent)

        # Image match is above threshold
        if (
            self.match_percent
            >= self.splits.list[self.splits.current_image_index].threshold
        ):

            # {b} image -- show that the threshold was met, but no "match" yet
            if self.splits.list[self.splits.current_image_index].below_flag:
                return False, True

            # Not a {b} image -- match found
            else:
                return True, True

        # {b} image -- we are below the threshold now and the threshold has
        # previously been met. It's a match
        elif above_split_threshold:
            return True, True

        # Threshold never met
        return False, False

    def _get_match_percent(
        self, curr_frame: numpy.ndarray, template: SplitDir._SplitImage
    ) -> float:
        """Get the percent likelihood that two images are the same.

        I do this by calculating the Euclidean distance between the two images.
        Euclidean distance is calculated by summing the squares of the value
        differences of each pixel in each channel when comparing two images of
        the same size, then taking the square root of that sum. For more
        information, see, e.g., https://en.wikipedia.org/wiki/Euclidean_distance.

        Fortunately, cv2.norm provides an easy way to do this by passing in
        normType=cv2.NORM_L2. In images with transparency, a mask must be
        supplied also which tells cv2.norm which pixels matter and which should
        be ignored.

        To generate a match value between 0 and 1, you need to normalize the
        result. This can be done by dividing the result by the largest possible
        Euclidean distance for the given image. Details on this are provided in
        split_dir.py's documentation.

        Args:
            frame (numpy.ndarray): The current comparison frame from the video
                feed.
            template (SplitDir._SplitImage): The template image to compare
                against.

        Returns:
            float: The percent likelihood that the template image and the frame
                are the same image, expressed as a float between 0 and 1.
        """
        euclidean_dist = cv2.norm(
            src1=template.image,
            src2=curr_frame,
            normType=cv2.NORM_L2,
            mask=template.mask,
        )
        return 1 - euclidean_dist / template.max_dist

    def _split(self) -> bool:
        """Handle the events immediately before, during, and after a split.

        The various flags set by this method are read by ui_controller, which
        references them to update the UI and send hotkey presses. Flags for
        _record are also set.

        Returns:
            bool: True if the thread wasn't killed / if this isn't the last
                split, otherwise False.
        """
        # Save now so we can execute the delay_duration block correctly
        # The split will have already changed, but we rely on these values
        # to execute that block so we need to save them now
        loop = self.splits.current_loop
        index = self.splits.current_image_index
        split_image = self.splits.list[index]

        # Handle delay
        if split_image.delay_duration > 0:
            # Save total_delay because if the user changes default delay in
            # settings during this method, we don't want the delay remaining
            # for this split to change
            self.split_delay_remaining = total_delay = split_image.delay_duration
            start_time = time.perf_counter()

            # Poll periodically, both to update self.split_delay_remaining,
            # which is read by ui_controller, and also to allow the user to
            # kill the thread. The same thing is done in the suspend_duration
            # block below.
            while (
                time.perf_counter() - start_time < total_delay
                and not self._compare_split_thread_finished
            ):
                self.split_delay_remaining = total_delay - (
                    time.perf_counter() - start_time
                )
                time.sleep(0.01)
            self.split_delay_remaining = None

            if self._compare_split_thread_finished:
                return False

        # Frames after this point belong to the next split image (frames
        # during a delay are ignored, as before). Set before the flags so the
        # UI can't advance before this is recorded.
        if split_image.pause_duration > 0:
            self._replay_after_seq = None
            self._replay_from_key = None
        else:
            self._replay_after_seq = (
                self._frame_seq if split_image.delay_duration > 0 else self._match_seq
            )
            self._replay_from_key = (index, loop)
            self._replay_deadline = time.perf_counter() + _ADVANCE_WAIT_S + 0.5

        # Set split flag
        self.pause_split_action = False
        self.dummy_split_action = False
        self.normal_split_action = False

        # Pause split; make sure recording is saved
        if split_image.pause_flag:
            self.save_recording = True
            self.pause_split_action = True

        # Dummy split; make sure recording doesn't stop
        elif split_image.dummy_flag:
            self.continue_recording = True
            self.dummy_split_action = True

        # Normal split; make sure recording is saved
        else:
            self.save_recording = True
            self.normal_split_action = True

        self._notify_action()

        # Don't pause splitter after very last split, just exit
        if index == len(self.splits.list) - 1 and loop == split_image.loops:

            # Wait for main thread to kill record_thread before returning.
            # Do this, because if this thread exits before ui_controller calls
            # safe_exit_record_thread, recording_enabled will be unset, and
            # record_thread won't save the recording properly.
            # The quick and dirty workaround is to prevent this thread from
            # exiting if recordings are active AND a save or continue flag has
            # been set. Once record_thread exits, those flags, if previously
            # set, will have been unset, terminating this loop.
            while self.record_thread.is_alive() and (
                self.save_recording or self.continue_recording
            ):
                time.sleep(0.01)

            return False

        # Handle post-split pause
        elif split_image.pause_duration > 0:
            # Save total_suspend because if the user changes default suspend in
            # settings during this method, we don't want the suspend remaining
            # for this split to change
            self.suspend_remaining = total_suspend = split_image.pause_duration
            start_time = time.perf_counter()
            while (
                time.perf_counter() - start_time < total_suspend
                and not self._compare_split_thread_finished
            ):
                self.suspend_remaining = total_suspend - (
                    time.perf_counter() - start_time
                )
                time.sleep(0.01)
            self.suspend_remaining = None
            self.suspend_display_highest = None
            self.suspend_display_threshold = None

        self._wait_for_split_advance((index, loop))
        return True

    ########################################
    #                                      #
    # Private compare_reset_thread Methods #
    #                                      #
    ########################################

    def _compare_reset(self) -> None:
        """Look for the reset image until a match is found, then reset."""
        if self._look_for_reset():
            self._reset()

    def _look_for_reset(self) -> bool:
        """Compare each frame from _capture with the reset image.

        The following flags are used to determine when to return a value:
            match_found: False until one of three conditions is met--
                1) The reset image's below_flag is False, and
                    match_percent >= threshold_percent
                2) above_reset_threshold is True and match_percent
                    < threshold_percent
                3) Either of the above is satisfied for the reset image
            above_reset_threshold: False until the reset image's below_flag
                is True, and match_percent >= threshold_percent

        Returns:
            bool: True if a match was found, False otherwise.
        """
        # Don't display match percents yet
        self.match_reset_percent = None
        self.highest_reset_percent = None

        # Handle special cases (first + second splits)
        if not self._handle_compare_reset_special_cases():
            return False

        # Start displaying match percents
        self.match_reset_percent = 0
        self.highest_reset_percent = 0
        self._compare_reset_queue = Queue(10)  # Get rid of old images
        above_reset_threshold = False
        match_found = False

        # Start comparing video with reset image
        while not self._compare_reset_thread_finished:

            # Restart method if we're back to first split and loop
            # (e.g. if user hit back button)
            if self.splits.current_image_index == 0 and self.splits.current_loop == 1:
                return self._look_for_reset()

            # Get current image
            frame = self._compare_reset_queue.get()
            if frame is None:
                continue

            # Check image against reset image
            match_found, above_reset_threshold = self._compare_with_reset_image(
                frame, above_reset_threshold
            )
            if match_found:
                break

        # Tell ui_controller not to display match percents
        self.match_reset_percent = None
        self.highest_reset_percent = None

        return match_found

    def _handle_compare_reset_special_cases(self) -> bool:
        """Handle special cases for compare_reset (first and second splits).

        Wait while on the first split (no comparisons). On the second split,
        we wait reset_wait_duration before beginning comparisons.

        One benefit of handling this before we set the match_percents to 0 in
        compare_reset is that the match percents don't flicker on, then off,
        when one of the conditions that would return False here is present and
        the thread would otherwise be killed.

        Returns:
            bool: True if the thread has been killed externally, False otherwise.
        """
        # Don't look for reset image on first split
        while (
            self.splits.current_image_index == 0
            and self.splits.current_loop == 1
            and not self._compare_reset_thread_finished
        ):
            time.sleep(0.01)

        # Get no. of loops of first split
        try:
            first_split_loop_count = self.splits.list[0].loops

        # If there is no first split, kill thread
        except IndexError:
            return False

        # Set conditions for current split being the second split
        if first_split_loop_count == 1:
            is_second_split = (
                self.splits.current_image_index == 1 and self.splits.current_loop == 1
            )
        else:
            is_second_split = (
                self.splits.current_image_index == 0 and self.splits.current_loop == 2
            )

        # Wait reset image's reset_wait_duration if this is the second split
        if is_second_split:
            reset_wait = self.splits.reset_image.reset_wait_duration
            start_time = time.perf_counter()
            while (
                time.perf_counter() - start_time < reset_wait
                and not self._compare_reset_thread_finished
            ):
                time.sleep(0.01)

        # Return True if thread should continue (ie it's not finished)
        return not self._compare_reset_thread_finished

    def _compare_with_reset_image(
        self, frame: numpy.ndarray, above_reset_threshold: bool
    ) -> Tuple[bool, bool]:
        """Check if a frame matches the reset image.

        First, checks the match percentage between the frame and the reset
        image. If the image is a match, returns True unless the reset image is
        a {b} image. In that case, wait until the match percent falls back
        beneath the threshold.

        Args:
            frame (numpy.ndarray): The sample frame for comparison.
            above_reset_threshold (bool): Whether the threshold has previously
                been met (useful for executing {b} flags).

        Returns:
            Tuple[bool, bool]: match_found and above_reset_threshold,
                respectively. If match_found is True, the image is a match. If
                above_reset_threshold is a match, the image is a match, but we
                wait until frames fall below the matching threshold before
                returning true for match_found (this is a {b} flag scenario).
        """
        # See _compare_with_split_image for comments -- logic is basically same
        self.match_reset_percent = self._get_match_percent(
            frame, self.splits.reset_image
        )
        if self.match_reset_percent > self.highest_reset_percent:
            self.highest_reset_percent = self.match_reset_percent

        if self.match_reset_percent >= self.splits.reset_image.threshold:
            if self.splits.reset_image.below_flag:
                return False, True
            else:
                return True, False

        elif above_reset_threshold:
            return True, True

        return False, False

    def _reset(self) -> None:
        """Handle the events immediately before, during, and after a reset.

        The various flags set by this method are read by ui_controller, which
        references them to update the UI and send hotkey presses.
        """
        # Kill compare_split_thread so that if there's a split currently
        # delaying, the reset image takes precedence
        self.safe_exit_compare_split_thread()

        # Handle delay
        reset_image = self.splits.reset_image
        if reset_image.delay_duration > 0:
            # Save total_delay because if the user changes default delay in
            # settings during this method, we don't want the delay remaining
            # to actually change until we're done here
            total_delay = reset_image.delay_duration
            self.reset_delay_remaining = total_delay
            start_time = time.perf_counter()

            # Poll periodically, both to update self.reset_delay_remaining,
            # which is read by ui_controller, and also to allow the user to
            # kill the thread. The same thing is done in the suspend_duration
            # block below.
            while (
                time.perf_counter() - start_time < total_delay
                and not self._compare_reset_thread_finished
            ):
                self.reset_delay_remaining = total_delay - (
                    time.perf_counter() - start_time
                )
                time.sleep(0.01)
            self.reset_delay_remaining = None

            # Cancel reset if killing thread early
            if self._compare_reset_thread_finished:
                return

        # Handle reset
        self.reset_split_action = True
        self._notify_action()
