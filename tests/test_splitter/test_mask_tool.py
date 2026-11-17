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
"""Tests for splitter.mask_tool."""

import cv2
import numpy
import pytest

from splitter import mask_tool


def _shared_image(tmp_path, name="003_splendidoNEW100_(84)_[5].png"):
    """Sender's split image: random pixels, opaque only in a box."""
    rng = numpy.random.default_rng(1)
    bgr = rng.integers(0, 256, (240, 320, 3), dtype=numpy.uint8)
    alpha = numpy.zeros((240, 320), numpy.uint8)
    alpha[60:100, 40:160] = 255
    path = tmp_path / name
    cv2.imwrite(str(path), numpy.dstack((bgr, alpha)))
    return path, bgr, alpha


def test_export_name_drops_only_the_threshold():
    assert mask_tool.export_name("003_splendidoNEW100_(84)_[5].png") == (
        "003_splendidoNEW100_[5].png"
    )
    assert mask_tool.export_name("004_shine.png") == "004_shine.png"


def test_existing_split_ignores_threshold(tmp_path):
    mine = tmp_path / "003_splendidoNEW100_(80)_[5].png"
    mine.write_bytes(b"")
    (tmp_path / "004_other.png").write_bytes(b"")
    found = mask_tool.existing_split(tmp_path, "x/003_splendidoNEW100_(84)_[5].png")
    assert found == mine
    assert mask_tool.existing_split(tmp_path, "x/005_new_(90).png") is None


def test_mask_goes_on_your_own_pixels(tmp_path):
    shared, _, alpha = _shared_image(tmp_path)
    mine = numpy.full((240, 320, 3), 77, numpy.uint8)

    mask = mask_tool.read_mask(shared)
    assert (mask == alpha).all()

    out = mask_tool.save(tmp_path / "out.png", mine, mask)
    saved = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert saved.shape == (240, 320, 4)
    assert (saved[:, :, :3] == 77).all()
    assert (saved[:, :, 3] == alpha).all()


def test_images_without_a_mask_are_refused(tmp_path):
    plain = tmp_path / "plain.png"
    cv2.imwrite(str(plain), numpy.zeros((240, 320, 3), numpy.uint8))
    with pytest.raises(ValueError):
        mask_tool.read_mask(plain)
    opaque = tmp_path / "opaque.png"
    cv2.imwrite(str(opaque), numpy.full((240, 320, 4), 255, numpy.uint8))
    with pytest.raises(ValueError):
        mask_tool.read_mask(opaque)
    empty = tmp_path / "empty.png"
    cv2.imwrite(str(empty), numpy.zeros((240, 320, 4), numpy.uint8))
    with pytest.raises(ValueError):
        mask_tool.read_mask(empty)


def test_large_frames_are_brought_to_comparison_size(tmp_path):
    big = tmp_path / "big.png"
    cv2.imwrite(str(big), numpy.full((480, 640, 3), 10, numpy.uint8))
    assert mask_tool.read_frame(big).shape == (240, 320, 3)


def _islands():
    alpha = numpy.zeros((240, 320), numpy.uint8)
    alpha[100, 50] = 255  # one-pixel island
    alpha[150, 200] = 255  # two islands close together...
    alpha[152, 203] = 255  # ...share one box
    return alpha


def test_islands_get_boxes_and_close_ones_share(tmp_path):
    assert mask_tool.island_boxes(_islands()) == [(50, 100, 50, 100), (200, 150, 203, 152)]


def test_boxes_never_cover_a_one_pixel_island():
    frame = numpy.full((240, 320, 3), 200, numpy.uint8)
    frame[100, 50] = (0, 0, 255)
    out = mask_tool.preview(frame, _islands(), (480, 360))
    # The island (scaled 1.5x) is still its own color, inside a box
    assert tuple(out[150, 75]) != mask_tool.OUTLINE
    assert out[150, 75][2] > out[150, 75][0]
    row = out[150]
    assert any(tuple(px) == mask_tool.OUTLINE for px in row[60:75])
    assert any(tuple(px) == mask_tool.OUTLINE for px in row[76:90])


def test_zoom_shows_only_mask_pixels_as_sharp_squares():
    image = numpy.full((240, 320, 3), 200, numpy.uint8)
    image[100, 50] = (0, 0, 255)
    alpha = numpy.zeros((240, 320), numpy.uint8)
    alpha[100, 50] = 255
    box = mask_tool.zoom_box(alpha, aspect=200 / 176)
    out = mask_tool.zoom(image, alpha, box, (200, 176))
    assert out.shape == (176, 200, 3)
    red = numpy.all(out == (0, 0, 255), axis=2)
    ys, xs = numpy.nonzero(red)
    # One pixel became one big square, everything else is panel grey
    assert red.sum() == (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1) >= 100
    assert numpy.all(out[~red] == mask_tool.PANEL_GREY)


def test_zoom_box_keeps_the_panel_shape_and_stays_in_the_frame():
    alpha = numpy.zeros((240, 320), numpy.uint8)
    alpha[0:3, 0:40] = 255
    x0, y0, x1, y1 = mask_tool.zoom_box(alpha, aspect=200 / 176)
    assert x0 >= 0 and y0 >= 0 and x1 < 320 and y1 < 240
    assert abs((x1 - x0 + 1) / (y1 - y0 + 1) - 200 / 176) < 0.05


def test_large_masks_are_scaled_down_to_fit():
    alpha = numpy.full((240, 320), 255, numpy.uint8)
    alpha[0, 0] = 0
    image = numpy.full((240, 320, 3), 9, numpy.uint8)
    box = mask_tool.zoom_box(alpha, aspect=200 / 176)
    assert mask_tool.zoom(image, alpha, box, (200, 176)).shape == (176, 200, 3)


def test_threshold_in_name():
    assert mask_tool.threshold_in_name("003_x_(84.5)_[15].png") == 84.5
    assert mask_tool.threshold_in_name("003_x_[15].png") is None
