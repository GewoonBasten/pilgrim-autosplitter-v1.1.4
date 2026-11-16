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

"""Split/hotkey flags emitted from a worker thread run on the UI thread."""

import threading
import time

from PyQt5.QtWidgets import QApplication

from ui.ui_controller import _InstantEvents


def _wait_for(app, condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.001)


def test_events_from_worker_threads_run_on_ui_thread_immediately():
    app = QApplication.instance() or QApplication([])
    ui_thread = threading.get_ident()
    split_ran, hotkey_ran = [], []
    events = _InstantEvents(
        lambda: split_ran.append(threading.get_ident()),
        lambda: hotkey_ran.append(threading.get_ident()),
    )

    for signal in (events.split_flags, events.hotkey_flags):
        worker = threading.Thread(target=signal.emit)
        worker.start()
        worker.join()

    _wait_for(app, lambda: split_ran and hotkey_ran)
    assert split_ran == [ui_thread]
    assert hotkey_ran == [ui_thread]


def test_errors_in_reaction_do_not_escape():
    app = QApplication.instance() or QApplication([])

    def boom():
        raise RuntimeError("test")

    events = _InstantEvents(boom, boom)
    events.split_flags.emit()
    events.hotkey_flags.emit()
    app.processEvents()  # must not raise
