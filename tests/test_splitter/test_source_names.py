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
"""Tests for splitter.source_names (the Linux part; Mac and Windows need
their own systems)."""

from splitter import source_names


def _node(root, number, name, index="0"):
    node = root / f"video{number}"
    node.mkdir()
    (node / "name").write_text(name + "\n")
    if index is not None:
        (node / "index").write_text(index + "\n")


def test_linux_names_match_dev_video_numbers(tmp_path):
    _node(tmp_path, 0, "Integrated Camera")
    _node(tmp_path, 1, "Integrated Camera", index="1")  # metadata node
    _node(tmp_path, 2, "USB Capture HDMI")
    _node(tmp_path, 10, "OBS Virtual Camera")
    assert source_names._linux_sources(str(tmp_path)) == [
        (0, "Integrated Camera"),
        (2, "USB Capture HDMI"),
        (10, "OBS Virtual Camera"),
    ]


def test_missing_name_falls_back_to_the_number(tmp_path):
    _node(tmp_path, 3, "", index=None)
    assert source_names._linux_sources(str(tmp_path)) == [(3, "Source 3")]


def test_no_devices_is_an_empty_list(tmp_path):
    assert source_names._linux_sources(str(tmp_path)) == []


def test_video_title_moves_left_only_when_the_button_needs_room():
    from ui.layout_apply import fit_left_of

    # Plenty of room (usual size): unchanged
    assert fit_left_of(260, 80, limit_right=400, min_x=187) == (260, 80)
    # Smallest size: moved left up to the view switch, then narrower
    assert fit_left_of(188, 80, limit_right=255, min_x=188) == (188, 67)
    assert fit_left_of(200, 40, limit_right=230, min_x=150) == (190, 40)
