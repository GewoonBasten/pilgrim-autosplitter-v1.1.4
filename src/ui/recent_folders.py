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
"""Remember where file pickers were last used, so the next one opens there.

Kept in settings, so it survives restarts. Frame pickers (mask tool and
threshold helper) share one memory: you usually make a split image and set
its threshold from the same burst.
"""

from pathlib import Path

import settings

MASK = "LAST_MASK_DIR"
FRAME = "LAST_FRAME_DIR"


def start_dir(key: str, fallback: str) -> str:
    """The folder last used for ``key`` if it still exists, else ``fallback``."""
    value = settings.get_str(key)
    if value not in ("", "None") and Path(value).is_dir():
        return value
    return fallback


def remember(key: str, picked_file: str) -> None:
    """Remember the folder of a file just picked."""
    settings.set_value(key, str(Path(picked_file).parent))
