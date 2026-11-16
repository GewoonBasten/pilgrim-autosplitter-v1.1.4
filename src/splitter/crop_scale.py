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

"""Keep the video crop on the same part of the picture at any capture size.

Crop insets are stored in pixels together with the capture size they were set
at (the reference size). When the capture size changes (another app such as
OBS switches the capture card's format), the insets are mapped onto the new
size, so the same part of the game stays cropped.

Capture cards change width by cutting edges off (or adding them), not by
squeezing the picture: a card that gives 2048x1080 with OBS and 1920x1080
without it shows the same picture at the same scale, with 64 pixels missing
on each side at 1920. So the height decides the scale, and a width
difference is split evenly over the left and right edges.
"""

from typing import Optional, Tuple

Insets = Tuple[int, int, int, int]
Size = Tuple[int, int]


def valid_size(size: object) -> Optional[Size]:
    """Return ``size`` as (width, height) when it is two positive ints."""
    if not isinstance(size, tuple) or len(size) != 2:
        return None
    try:
        width, height = int(size[0]), int(size[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return (width, height)


def _round(value: float) -> int:
    return max(0, int(value + 0.5))


def scale_insets(insets: Insets, ref_size: Optional[Size], size: Optional[Size]) -> Insets:
    """Map (left, right, top, bottom) insets set at ``ref_size`` onto ``size``.

    Unknown sizes, or the same size, leave the insets unchanged.
    """
    ref = valid_size(ref_size)
    now = valid_size(size)
    if ref is None or now is None or ref == now:
        return tuple(insets)  # type: ignore[return-value]
    left, right, top, bottom = insets
    scale = now[1] / ref[1]
    # Width the reference picture would have at this scale, minus the width
    # we actually get: that's what the card cut off (or added) at the sides
    edge = (ref[0] * scale - now[0]) / 2
    return (
        _round(left * scale - edge),
        _round(right * scale - edge),
        _round(top * scale),
        _round(bottom * scale),
    )
