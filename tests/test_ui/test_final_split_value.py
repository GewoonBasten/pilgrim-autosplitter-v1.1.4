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
"""After the last split, the value it split at stays for the UI."""

from ui.split_navigation import navigate_to_next_split


class _Split:
    loops = 1


class _Splits:
    def __init__(self, count, index):
        self.list = [_Split() for _ in range(count)]
        self.current_image_index = index
        self.current_loop = 1

    def next_split_image(self):
        self.current_image_index += 1


class _Splitter:
    def __init__(self, count, index):
        self.splits = _Splits(count, index)
        self.last_match_highest = 0.885
        self.final_split_display = None
        self.continue_recording = False
        self.stopped = False

    def safe_exit_record_thread(self):
        pass

    def restart_record_thread(self):
        pass

    def safe_exit_compare_split_thread(self):
        self.stopped = True

    def safe_exit_compare_reset_thread(self):
        pass


def test_only_the_last_split_counts():
    from splitter.splitter import Splitter

    splitter = Splitter.__new__(Splitter)
    splitter.splits = _Splits(count=3, index=1)
    assert not splitter._at_last_split()
    splitter.splits.current_image_index = 2
    assert splitter._at_last_split()
    splitter.splits.list[2].loops = 3  # a looping last split: only its last loop
    assert not splitter._at_last_split()
    splitter.splits.current_loop = 3
    assert splitter._at_last_split()
