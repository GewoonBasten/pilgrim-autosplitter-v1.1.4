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

"""Tests for splitter.crop_scale."""

from splitter.crop_scale import scale_insets, valid_size


def test_same_or_unknown_size_keeps_insets():
    insets = (316, 322, 4, 6)
    assert scale_insets(insets, (2048, 1080), (2048, 1080)) == insets
    assert scale_insets(insets, None, (1920, 1080)) == insets
    assert scale_insets(insets, (2048, 1080), None) == insets


def test_insets_scale_per_axis():
    assert scale_insets((316, 322, 0, 0), (2048, 1080), (1920, 1080)) == (
        296,
        302,
        0,
        0,
    )
    assert scale_insets((100, 100, 40, 40), (1920, 1080), (1280, 720)) == (
        67,
        67,
        27,
        27,
    )


def test_round_trip_stays_within_a_pixel():
    insets = (316, 322, 13, 9)
    there = scale_insets(insets, (2048, 1080), (1280, 720))
    back = scale_insets(there, (1280, 720), (2048, 1080))
    assert all(abs(a - b) <= 2 for a, b in zip(insets, back))


def test_valid_size():
    assert valid_size((1920, 1080)) == (1920, 1080)
    assert valid_size((0, 1080)) is None
    assert valid_size(None) is None
    assert valid_size("1920x1080") is None
