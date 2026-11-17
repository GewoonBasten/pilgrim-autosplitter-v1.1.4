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
"""Show the app's colors correctly on wide-color (P3) screens such as OLEDs.

Qt 5 on macOS doesn't say which color space its windows are drawn in, so
macOS shows the plain sRGB colors in the screen's own, wider color space:
on an OLED monitor everything looks oversaturated, while a normal screen looks
fine. Tagging every window as sRGB lets macOS convert the colors per screen.

macOS only; does nothing elsewhere and never stops the app if it fails.
"""

import ctypes
import ctypes.util
import platform

from PyQt5.QtCore import QEvent, QObject

_objc = None


def _runtime():
    """Objective-C runtime calls needed to reach NSWindow (loaded once)."""
    global _objc
    if _objc is None:
        lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/AppKit.framework/AppKit"
        )
        lib.objc_getClass.restype = ctypes.c_void_p
        lib.objc_getClass.argtypes = [ctypes.c_char_p]
        lib.sel_registerName.restype = ctypes.c_void_p
        lib.sel_registerName.argtypes = [ctypes.c_char_p]
        address = ctypes.cast(lib.objc_msgSend, ctypes.c_void_p).value
        send0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            address
        )
        send1 = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(address)
        srgb = send0(
            lib.objc_getClass(b"NSColorSpace"), lib.sel_registerName(b"sRGBColorSpace")
        )
        _objc = (
            send0,
            send1,
            lib.sel_registerName(b"window"),
            lib.sel_registerName(b"setColorSpace:"),
            srgb,
        )
    return _objc


def tag_window_srgb(widget) -> None:
    """Tell macOS this window is drawn in sRGB."""
    send0, send1, sel_window, sel_set_color_space, srgb = _runtime()
    view = int(widget.winId())  # NSView of the Qt window
    if not view or not srgb:
        return
    window = send0(view, sel_window)
    if window:
        send1(window, sel_set_color_space, srgb)


class _TagOnShow(QObject):
    """Tags each top-level window (main window and every dialog) when shown."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt name)
        if event.type() == QEvent.Show:
            try:
                if obj.isWidgetType() and obj.isWindow():
                    tag_window_srgb(obj)
            except Exception:
                pass
        return False


def install(app) -> None:
    """Tag all windows as sRGB on macOS; no-op elsewhere."""
    if platform.system() != "Darwin":
        return
    try:
        _runtime()
    except Exception:
        return
    app._srgb_tagger = _TagOnShow(app)
    app.installEventFilter(app._srgb_tagger)
