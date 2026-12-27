"""Mac에 연결된 소리 장치, 화면 잠금, 전역 단축키를 다뤄요."""

import ctypes
from collections.abc import Callable
from ctypes import POINTER, byref, c_int32, c_long, c_uint32, c_void_p
from dataclasses import dataclass

_FRAMEWORKS = "/System/Library/Frameworks"


def _code(text: str) -> int:
    return int.from_bytes(text.encode("ascii"), "big")


# --- 소리 장치 (CoreAudio) ---


class _Address(ctypes.Structure):
    _fields_ = [("selector", c_uint32), ("scope", c_uint32), ("element", c_uint32)]


@dataclass(frozen=True)
class OutputDevice:
    uid: str
    name: str
    transport: str
    source: str  # 내장 출력이 스피커인지 헤드폰 단자인지
    terminals: frozenset[int]
    plugged_in: bool


_SYSTEM = 1
_BLUETOOTH = {"blue", "blea"}
# CoreAudio의 헤드폰, USB 규격의 헤드폰과 헤드셋이에요.
_HEADPHONE_TERMINALS = {_code("hdph"), 0x0302, 0x0402}


def is_headphones(device: OutputDevice) -> bool:
    """블루투스는 스피커와 구별할 방법이 없어서 모두 헤드폰으로 봐요."""
    return device.plugged_in and (
        device.transport in _BLUETOOTH
        or device.source == "hdpn"
        or bool(device.terminals & _HEADPHONE_TERMINALS)
    )


def output_devices() -> list[OutputDevice]:
    found = []
    for device in _numbers(_SYSTEM, "dev#"):
        streams = _numbers(device, "stm#", "outp")
        if not streams:
            continue
        jack = _numbers(device, "jack", "outp")
        found.append(
            OutputDevice(
                uid=_string(device, "uid "),
                name=_string(device, "lnam"),
                transport=_first_code(device, "tran"),
                source=_first_code(device, "ssrc", "outp"),
                terminals=frozenset(n for stream in streams for n in _numbers(stream, "term")),
                plugged_in=jack[:1] != [0],
            )
        )
    return found


def default_input_device() -> int:
    return (_numbers(_SYSTEM, "dIn ") or [0])[0]


def _numbers(target: int, selector: str, scope: str = "glob") -> list[int]:
    """UInt32로 된 속성을 읽어요. 장치에 그 속성이 없으면 빈 목록이에요."""
    audio = _core_audio()
    address = _Address(_code(selector), _code(scope), 0)
    size = c_uint32()
    if audio.AudioObjectGetPropertyDataSize(target, byref(address), 0, None, byref(size)):
        return []
    values = (c_uint32 * (size.value // 4))()
    if audio.AudioObjectGetPropertyData(target, byref(address), 0, None, byref(size), values):
        return []
    return list(values[: size.value // 4])


def _first_code(target: int, selector: str, scope: str = "glob") -> str:
    values = _numbers(target, selector, scope)
    return values[0].to_bytes(4, "big").decode("latin-1") if values else ""


def _string(target: int, selector: str) -> str:
    address = _Address(_code(selector), _code("glob"), 0)
    size, text = c_uint32(ctypes.sizeof(c_void_p)), c_void_p()
    if _core_audio().AudioObjectGetPropertyData(
        target, byref(address), 0, None, byref(size), byref(text)
    ) or not text:
        return ""
    foundation = ctypes.CDLL(f"{_FRAMEWORKS}/CoreFoundation.framework/CoreFoundation")
    foundation.CFStringGetCString.argtypes = [c_void_p, ctypes.c_char_p, c_long, c_uint32]
    foundation.CFStringGetCString.restype = ctypes.c_bool
    foundation.CFRelease.argtypes = [c_void_p]
    buffer = ctypes.create_string_buffer(1024)
    utf8 = 0x08000100
    read = foundation.CFStringGetCString(text, buffer, len(buffer), utf8)
    foundation.CFRelease(text)
    return buffer.value.decode() if read else ""


def _core_audio():
    audio = ctypes.CDLL(f"{_FRAMEWORKS}/CoreAudio.framework/CoreAudio")
    audio.AudioObjectGetPropertyDataSize.argtypes = [
        c_uint32, POINTER(_Address), c_uint32, c_void_p, POINTER(c_uint32),
    ]  # fmt: skip
    audio.AudioObjectGetPropertyData.argtypes = [
        c_uint32, POINTER(_Address), c_uint32, c_void_p, POINTER(c_uint32), c_void_p,
    ]  # fmt: skip
    return audio


# --- 화면 잠금 ---


def screen_locked() -> bool:
    """잠금, 화면 꺼짐, 다른 사용자로 전환을 모두 자리를 비운 것으로 봐요."""
    import Quartz

    session = Quartz.CGSessionCopyCurrentDictionary()
    if not session or not session.get("kCGSSessionOnConsoleKey"):
        return True
    return bool(
        session.get("CGSSessionScreenIsLocked")
        or Quartz.CGDisplayIsAsleep(Quartz.CGMainDisplayID())
    )


# --- 전역 단축키 (Carbon). 손쉬운 사용 권한이 필요 없는 방식이에요. ---


class _EventType(ctypes.Structure):
    _fields_ = [("event_class", c_uint32), ("kind", c_uint32)]


class _HotKeyID(ctypes.Structure):
    _fields_ = [("signature", c_uint32), ("id", c_uint32)]


_Handler = ctypes.CFUNCTYPE(c_int32, c_void_p, c_void_p, c_void_p)
_KEY_P = 35
_CONTROL_OPTION_COMMAND = 0x1000 | 0x0800 | 0x0100
_HOT_KEY_PRESSED = 5
_registered = []


def register_pause_key(action: Callable[[], None]) -> bool:
    """Control+Option+Command+P를 어느 앱에서나 쓸 수 있게 등록해요."""
    carbon = ctypes.CDLL(f"{_FRAMEWORKS}/Carbon.framework/Carbon")
    carbon.GetApplicationEventTarget.restype = c_void_p
    carbon.InstallEventHandler.argtypes = [
        c_void_p, _Handler, ctypes.c_ulong, POINTER(_EventType), c_void_p, c_void_p,
    ]  # fmt: skip
    carbon.RegisterEventHotKey.argtypes = [
        c_uint32, c_uint32, _HotKeyID, c_void_p, c_uint32, POINTER(c_void_p),
    ]  # fmt: skip

    def handle(_call, _event, _data) -> int:
        action()
        return 0

    handler, key = _Handler(handle), c_void_p()
    target = carbon.GetApplicationEventTarget()
    event = _EventType(_code("keyb"), _HOT_KEY_PRESSED)
    if carbon.InstallEventHandler(target, handler, 1, byref(event), None, None):
        return False
    if carbon.RegisterEventHotKey(
        _KEY_P, _CONTROL_OPTION_COMMAND, _HotKeyID(_code("nscr"), 1), target, 0, byref(key)
    ):
        return False
    _registered.append((handler, key))  # 앱이 켜져 있는 동안 사라지면 안 돼요.
    return True
