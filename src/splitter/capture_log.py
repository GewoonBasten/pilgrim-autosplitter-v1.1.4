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

"""Plain-text capture diagnostics log.

One file per app session in ``paths.default_logs_dir()``. Each line is a
timestamp, an event name, and ``key=value`` fields, e.g.::

    17:02:11.482 stats cpu=14% fps=59.9 dupes=30 max_gap_ms=34.1 late=0 drops=0
    17:02:12.015 left_without_match split="shine get" peak=97.84% threshold=98.00%

The log answers "why was a split missed?":
- ``stats`` (once per second while video is on): the whole app's CPU use
  (100% = one core fully busy), frames received per second,
  identical consecutive frames, the longest gap between frames, and frames the
  comparison couldn't keep up with.
- ``match``: a split image matched (peak %, how many frames were compared).
- ``left_without_match``: the split image changed without an autosplit (you
  split manually, skipped, or undid). Its peak % vs threshold shows whether the
  right frame was seen but scored too low, or never seen at all.
- ``replay``: frames that arrived while the next split image was loading were
  checked against it afterwards.
- ``capture_lost`` / ``capture_reconnected`` / ``capture_reconnect_failed``:
  the video source stopped delivering frames and the app tried to get it back.

Logging never raises; a failure just turns the log off for the session.
"""

from datetime import datetime
from pathlib import Path
import threading
from typing import Optional

import paths
import settings


class CaptureLog:
    """Thread-safe, line-at-a-time diagnostics log."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._directory = directory
        self._file = None
        self._failed = False
        self.path: Optional[Path] = None

    @staticmethod
    def enabled() -> bool:
        try:
            return settings.get_bool("CAPTURE_LOG_ENABLED")
        except Exception:
            return False

    @staticmethod
    def pct(value: Optional[float]) -> str:
        """Format a 0-1 match value as a percent with two decimals."""
        if value is None:
            return "n/a"
        return f"{float(value) * 100:.2f}%"

    def write(self, event: str, **fields) -> None:
        if self._failed or not self.enabled():
            return
        parts = [datetime.now().strftime("%H:%M:%S.%f")[:-3], event]
        for key, value in fields.items():
            if isinstance(value, float):
                value = f"{value:.1f}"
            value = str(value)
            if " " in value or value == "":
                value = '"' + value.replace('"', "'") + '"'
            parts.append(f"{key}={value}")
        line = " ".join(parts) + "\n"
        with self._lock:
            handle = self._open()
            if handle is None:
                return
            try:
                handle.write(line)
                handle.flush()
            except OSError:
                self._failed = True

    def _open(self):
        if self._file is not None:
            return self._file
        try:
            directory = self._directory or paths.default_logs_dir()
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.path = directory / f"capture_{stamp}.log"
            self._file = open(self.path, "a", encoding="utf-8")
        except OSError:
            self._failed = True
            return None
        return self._file
