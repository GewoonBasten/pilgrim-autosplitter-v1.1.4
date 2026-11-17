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
"""Make a split image from a shared mask (Autosplitter Settings ▸ Mask tool).

A split image's mask is its transparency: transparent pixels are ignored when
matching. Someone shares their split image; this takes its transparency and
puts it on your own frame (a burst frame or screenshot, already cropped and at
the comparison size), so the split image has your pixels and their mask.

The threshold is never taken over, and the sender's pixels aren't used to
judge yours: capture cards differ in color. The new file gets no threshold in
its name; the threshold helper scores your own frames and sets one after.
"""

from pathlib import Path
import re
from typing import List, Optional, Tuple

import cv2
import numpy

from settings import COMPARISON_FRAME_HEIGHT, COMPARISON_FRAME_WIDTH

_SIZE = (COMPARISON_FRAME_WIDTH, COMPARISON_FRAME_HEIGHT)
# Same pattern the splitter and threshold helper use for the _(98.5) flag
_THRESHOLD_FLAG = re.compile(r"_\((.+?)\)")

# Preview colors (BGR): boxes like the hotkey field focus color, and the
# grey of the video and split panels for pixels the mask ignores
OUTLINE = (236, 160, 62)
PANEL_GREY = (85, 85, 85)

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1 (inclusive), comparison pixels


def read_shared(path) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Shared split image (BGR) and its transparency, at the comparison size.

    Raises:
        ValueError: Unreadable, no transparency, or nothing left to compare.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("That file couldn't be read as an image.")
    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(
            "This image has no transparent parts, so there's no mask in it."
        )
    # Resized the way split images are loaded (SplitDir), so the mask lands
    # on exactly the pixels it would when used as a split image
    resized = cv2.resize(raw, _SIZE, interpolation=cv2.INTER_AREA)
    alpha = resized[:, :, 3]
    if cv2.countNonZero(alpha) == 0:
        raise ValueError("This image is fully transparent, so nothing would be compared.")
    if cv2.countNonZero(alpha) == alpha.size and int(alpha.min()) == 255:
        raise ValueError(
            "This image has no transparent parts, so there's no mask in it."
        )
    return numpy.ascontiguousarray(resized[:, :, :3]), numpy.ascontiguousarray(alpha)


def read_mask(path) -> numpy.ndarray:
    """Transparency of a shared split image, at the comparison size."""
    return read_shared(path)[1]


def read_frame(path) -> numpy.ndarray:
    """Your frame (BGR) at the comparison size."""
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("That file couldn't be read as an image.")
    if (frame.shape[1], frame.shape[0]) != _SIZE:
        frame = cv2.resize(frame, _SIZE, interpolation=cv2.INTER_AREA)
    return frame


def combine(frame: numpy.ndarray, alpha: numpy.ndarray) -> numpy.ndarray:
    """Your frame with the shared transparency (BGRA, ready to save as PNG)."""
    return numpy.dstack((frame, alpha))


def island_boxes(alpha: numpy.ndarray, merge_gap: int = 3) -> List[Box]:
    """Boxes around the mask's islands; islands this close share one box."""
    solid = (alpha > 0).astype(numpy.uint8)
    size = 2 * merge_gap + 1
    grown = cv2.dilate(solid, numpy.ones((size, size), numpy.uint8))
    count, labels = cv2.connectedComponents(grown, connectivity=8)
    boxes: List[Box] = []
    for label in range(1, count):
        ys, xs = numpy.nonzero((labels == label) & (solid > 0))
        if len(xs):
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    return boxes


def preview(
    frame: numpy.ndarray, alpha: numpy.ndarray, size: Tuple[int, int], gap: int = 4
) -> numpy.ndarray:
    """Your frame at ``size`` with a box drawn around each mask island (BGR).

    Boxes sit ``gap`` preview pixels outside the island, so they never cover
    a mask pixel: a one-pixel island stays visible inside its box.
    """
    out = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    sx = size[0] / frame.shape[1]
    sy = size[1] / frame.shape[0]
    for x0, y0, x1, y1 in island_boxes(alpha):
        top_left = (int(x0 * sx) - gap, int(y0 * sy) - gap)
        bottom_right = (int((x1 + 1) * sx) + gap - 1, int((y1 + 1) * sy) + gap - 1)
        cv2.rectangle(out, top_left, bottom_right, OUTLINE, 2)
    return out


def zoom_box(alpha: numpy.ndarray, aspect: float, pad: int = 2, minimum: int = 10) -> Box:
    """Area to zoom in on: all of the mask, padded, at the panel's aspect."""
    ys, xs = numpy.nonzero(alpha > 0)
    height, width = alpha.shape
    x0, x1 = int(xs.min()) - pad, int(xs.max()) + pad
    y0, y1 = int(ys.min()) - pad, int(ys.max()) + pad
    w = max(x1 - x0 + 1, minimum)
    h = max(y1 - y0 + 1, minimum)
    # Grow the short side so the crop has the panel's shape
    if w / h < aspect:
        w = int(round(h * aspect))
    else:
        h = int(round(w / aspect))
    w, h = min(w, width), min(h, height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(round(min(max(cx - w / 2, 0), width - w)))
    y0 = int(round(min(max(cy - h / 2, 0), height - h)))
    return (x0, y0, x0 + w - 1, y0 + h - 1)


def zoom(
    image: numpy.ndarray, alpha: numpy.ndarray, box: Box, size: Tuple[int, int]
) -> numpy.ndarray:
    """``box`` of ``image`` enlarged to fit ``size``, showing only mask pixels.

    Enlarged by a whole factor without smoothing, so each pixel is a sharp
    square; pixels the mask ignores are panel grey.
    """
    x0, y0, x1, y1 = box
    crop = image[y0 : y1 + 1, x0 : x1 + 1].copy()
    crop[alpha[y0 : y1 + 1, x0 : x1 + 1] == 0] = PANEL_GREY
    ch, cw = crop.shape[:2]
    factor = min(size[0] / cw, size[1] / ch)
    if factor >= 1:
        factor = int(factor)
        scaled = cv2.resize(
            crop, (cw * factor, ch * factor), interpolation=cv2.INTER_NEAREST
        )
    else:
        scaled = cv2.resize(
            crop,
            (max(1, int(cw * factor)), max(1, int(ch * factor))),
            interpolation=cv2.INTER_AREA,
        )
    canvas = numpy.full((size[1], size[0], 3), PANEL_GREY, numpy.uint8)
    sh, sw = scaled.shape[:2]
    top, left = (size[1] - sh) // 2, (size[0] - sw) // 2
    canvas[top : top + sh, left : left + sw] = scaled
    return canvas


def split_key(name: str) -> str:
    """File stem without its threshold flag: the same split for anyone."""
    return _THRESHOLD_FLAG.sub("", Path(name).stem, count=1)


def threshold_in_name(name: str) -> Optional[float]:
    """Threshold flag in a file name as a percentage, or None."""
    found = _THRESHOLD_FLAG.search(Path(name).stem)
    if not found:
        return None
    try:
        return float(found.group(1))
    except ValueError:
        return None


def export_name(mask_path) -> str:
    """The shared image's file name with its threshold flag removed."""
    return split_key(Path(mask_path).name) + ".png"


def existing_split(folder, mask_path) -> Optional[Path]:
    """Your split image for the same split (any threshold), if there is one."""
    key = split_key(Path(mask_path).name)
    matches: List[Path] = [
        p for p in sorted(Path(folder).glob("*.png")) if split_key(p.name) == key
    ]
    return matches[0] if matches else None


def save(path, frame: numpy.ndarray, alpha: numpy.ndarray) -> Path:
    """Write the new split image. Raises OSError if it can't be written."""
    path = Path(path)
    if not cv2.imwrite(str(path), combine(frame, alpha)):
        raise OSError(f"Couldn't write {path.name}.")
    return path
