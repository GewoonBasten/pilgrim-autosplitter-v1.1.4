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
"""Names for capture sources, in exactly the order OpenCV numbers them.

The app opens sources by number (cv2.VideoCapture(n)). A name only helps if
it belongs to that same number, so each system asks for the device list the
way OpenCV's backend does:

- macOS (AVFoundation): video + muxed devices, sorted by uniqueID with
  NSString compare:, then the number is the position in that list.
- Windows (DirectShow, which Pilgrim uses there): the system device
  enumerator's video input category, in enumeration order; a device whose
  property bag can't be opened is skipped and gets no number, like OpenCV.
- Linux (V4L2): number n is /dev/video<n>; its name is in sysfs.

Anything that fails returns None, and the caller falls back to numbers.
"""

from pathlib import Path
import platform
from typing import List, Optional, Tuple

Source = Tuple[int, str]  # (OpenCV index, name)


def list_sources() -> Optional[List[Source]]:
    """Capture sources as (index, name), or None if names can't be read."""
    try:
        system = platform.system()
        if system == "Darwin":
            return _mac_sources()
        if system == "Windows":
            return _windows_sources()
        if system == "Linux":
            return _linux_sources()
    except Exception:
        return None
    return None


def fallback_name(index: int) -> str:
    return f"Source {index}"


# macOS ######################################################################


def _mac_sources() -> List[Source]:
    import ctypes
    import ctypes.util
    import functools

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    avf = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
    )
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    vp = ctypes.c_void_p

    # objc_msgSend with the exact signature of each call (needed on Apple
    # silicon, where it isn't a varargs function)
    send_obj = ctypes.CFUNCTYPE(vp, vp, vp)(address)
    send_obj_obj = ctypes.CFUNCTYPE(vp, vp, vp, vp)(address)
    send_obj_index = ctypes.CFUNCTYPE(vp, vp, vp, ctypes.c_ulong)(address)
    send_count = ctypes.CFUNCTYPE(ctypes.c_ulong, vp, vp)(address)
    send_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, vp, vp)(address)
    send_compare = ctypes.CFUNCTYPE(ctypes.c_long, vp, vp, vp)(address)

    def sel(name: str):
        return objc.sel_registerName(name.encode())

    video = vp.in_dll(avf, "AVMediaTypeVideo").value
    muxed = vp.in_dll(avf, "AVMediaTypeMuxed").value
    device_class = objc.objc_getClass(b"AVCaptureDevice")
    devices = send_obj_obj(
        send_obj_obj(device_class, sel("devicesWithMediaType:"), video),
        sel("arrayByAddingObjectsFromArray:"),
        send_obj_obj(device_class, sel("devicesWithMediaType:"), muxed),
    )

    entries = []
    for i in range(send_count(devices, sel("count"))):
        device = send_obj_index(devices, sel("objectAtIndex:"), i)
        unique_id = send_obj(device, sel("uniqueID"))
        name = send_cstr(send_obj(device, sel("localizedName")), sel("UTF8String"))
        entries.append((unique_id, (name or b"").decode("utf-8", "replace")))

    # Same order as OpenCV: [d1.uniqueID compare:d2.uniqueID]
    def compare(a, b) -> int:
        return int(send_compare(a[0], sel("compare:"), b[0]))

    entries.sort(key=functools.cmp_to_key(compare))
    return [(i, name or fallback_name(i)) for i, (_, name) in enumerate(entries)]


# Windows ####################################################################


def _windows_sources() -> List[Source]:
    from ctypes import POINTER, c_int, c_ulong, c_ulonglong, c_void_p

    import comtypes
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
    from comtypes.persist import IPropertyBag

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
        # Only up to BindToStorage; earlier slots keep the vtable order
        _methods_ = [
            COMMETHOD([], HRESULT, "GetClassID", (["out"], POINTER(GUID), "pClassID")),
            COMMETHOD([], HRESULT, "IsDirty"),
            COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "pStm")),
            COMMETHOD(
                [], HRESULT, "Save", (["in"], c_void_p, "pStm"), (["in"], c_int, "fClearDirty")
            ),
            COMMETHOD([], HRESULT, "GetSizeMax", (["out"], POINTER(c_ulonglong), "pcbSize")),
            COMMETHOD(
                [],
                HRESULT,
                "BindToObject",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riidResult"),
                (["out"], POINTER(c_void_p), "ppvResult"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "BindToStorage",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riid"),
                (["out"], POINTER(POINTER(IUnknown)), "ppvObj"),
            ),
        ]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "Next",
                (["in"], c_ulong, "celt"),
                (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                (["out"], POINTER(c_ulong), "pceltFetched"),
            ),
        ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "CreateClassEnumerator",
                (["in"], POINTER(GUID), "clsidDeviceClass"),
                (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                (["in"], c_ulong, "dwFlags"),
            ),
        ]

    system_device_enum = GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")
    video_input_category = GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")

    dev_enum = comtypes.CoCreateInstance(system_device_enum, interface=ICreateDevEnum)
    try:
        monikers = dev_enum.CreateClassEnumerator(video_input_category, 0)
    except (ValueError, comtypes.COMError):
        return []  # no video devices: the category is empty
    if not monikers:
        return []

    sources: List[Source] = []
    while True:
        try:
            moniker, fetched = monikers.Next(1)
        except (ValueError, comtypes.COMError):
            break
        if not fetched or not moniker:
            break
        try:
            bag = moniker.BindToStorage(None, None, IPropertyBag._iid_).QueryInterface(
                IPropertyBag
            )
        except (ValueError, comtypes.COMError):
            continue  # OpenCV skips it too, so it gets no number
        index = len(sources)
        name = None
        for key in ("FriendlyName", "Description"):  # OpenCV's order
            try:
                name = bag.Read(key, pErrorLog=None)
                break
            except (ValueError, comtypes.COMError):
                continue
        sources.append((index, str(name) if name else fallback_name(index)))
    return sources


# Linux ######################################################################


def _linux_sources(root: str = "/sys/class/video4linux") -> List[Source]:
    sources: List[Source] = []
    for node in sorted(Path(root).glob("video*"), key=lambda p: _node_number(p.name)):
        number = _node_number(node.name)
        if number < 0:
            continue
        # A camera often has extra nodes (metadata); only its first one
        # (index 0) gives video
        index_file = node / "index"
        if index_file.is_file() and index_file.read_text().strip() not in ("", "0"):
            continue
        name_file = node / "name"
        name = name_file.read_text().strip() if name_file.is_file() else ""
        sources.append((number, name or fallback_name(number)))
    return sources


def _node_number(name: str) -> int:
    digits = name[len("video") :]
    return int(digits) if digits.isdigit() else -1
