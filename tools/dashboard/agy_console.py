"""Read and type into the console of a running Agy (agy.exe) session.

    python agy_console.py read  <pid>            print the visible screen text
    python agy_console.py send  <pid> <file>     type the file's text, then Enter
    python agy_console.py find                   print the pid of the running agy.exe

Works on Windows only: the helper detaches from its own console, attaches to the
console of the target process, and uses ReadConsoleOutputCharacterW and
WriteConsoleInputW. Nothing is focused or clicked, so the user's screen is left
alone.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
FILE_SHARE_RW = 0x3
OPEN_EXISTING = 3
KEY_EVENT = 0x0001


class COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]


class SMALL_RECT(ctypes.Structure):
    _fields_ = [("Left", ctypes.c_short), ("Top", ctypes.c_short), ("Right", ctypes.c_short),
                ("Bottom", ctypes.c_short)]


class CSBI(ctypes.Structure):
    _fields_ = [("dwSize", COORD), ("dwCursorPosition", COORD), ("wAttributes", wintypes.WORD),
                ("srWindow", SMALL_RECT), ("dwMaximumWindowSize", COORD)]


class KEY_EVENT_RECORD(ctypes.Structure):
    _fields_ = [("bKeyDown", wintypes.BOOL), ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD), ("wVirtualScanCode", wintypes.WORD),
                ("uChar", wintypes.WCHAR), ("dwControlKeyState", wintypes.DWORD)]


class _EV(ctypes.Union):
    _fields_ = [("KeyEvent", KEY_EVENT_RECORD), ("_pad", ctypes.c_byte * 16)]


class INPUT_RECORD(ctypes.Structure):
    _fields_ = [("EventType", wintypes.WORD), ("Event", _EV)]


def find() -> int | None:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq agy.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[0].lower() == "agy.exe":
            return int(parts[1])
    return None


def _attach(pid: int) -> None:
    k32.FreeConsole()
    if not k32.AttachConsole(int(pid)):
        raise SystemExit(f"AttachConsole({pid}) failed: {ctypes.get_last_error()}")


def _handle(name: str):
    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(name, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_RW, None, OPEN_EXISTING, 0, None)
    if h in (None, wintypes.HANDLE(-1).value):
        raise SystemExit(f"open {name} failed: {ctypes.get_last_error()}")
    return h


def read(pid: int) -> str:
    _attach(pid)
    h = _handle("CONOUT$")
    info = CSBI()
    k32.GetConsoleScreenBufferInfo(h, ctypes.byref(info))
    w = info.dwSize.X
    top, bottom = info.srWindow.Top, info.srWindow.Bottom
    lines = []
    buf = ctypes.create_unicode_buffer(w + 1)
    n = wintypes.DWORD()
    for y in range(top, bottom + 1):
        k32.ReadConsoleOutputCharacterW(h, buf, w, COORD(0, y), ctypes.byref(n))
        lines.append(buf.value[: n.value].rstrip())
    k32.CloseHandle(h)
    k32.FreeConsole()
    return "\n".join(lines).rstrip()


def _key(ch: str, down: bool, vk: int = 0) -> INPUT_RECORD:
    r = INPUT_RECORD()
    r.EventType = KEY_EVENT
    r.Event.KeyEvent.bKeyDown = down
    r.Event.KeyEvent.wRepeatCount = 1
    r.Event.KeyEvent.wVirtualKeyCode = vk
    r.Event.KeyEvent.uChar = ch
    return r


def send(pid: int, text: str, enter: bool = True) -> None:
    _attach(pid)
    h = _handle("CONIN$")
    recs = []
    # newlines inside the message become spaces: Enter would submit early
    for ch in " ".join(text.replace("\r", "").split("\n")):
        recs += [_key(ch, True), _key(ch, False)]
    arr = (INPUT_RECORD * len(recs))(*recs)
    n = wintypes.DWORD()
    k32.WriteConsoleInputW(h, arr, len(recs), ctypes.byref(n))
    if enter:
        import time

        time.sleep(0.4)
        e = (INPUT_RECORD * 2)(_key("\r", True, 0x0D), _key("\r", False, 0x0D))
        k32.WriteConsoleInputW(h, e, 2, ctypes.byref(n))
    k32.CloseHandle(h)
    k32.FreeConsole()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "find":
        print(find() or "")
    elif cmd == "read":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        text = read(int(sys.argv[2]))
        sys.stdout.write(text + "\n")
    elif cmd == "send":
        with open(sys.argv[3], encoding="utf-8") as f:
            send(int(sys.argv[2]), f.read(), enter=(len(sys.argv) < 5 or sys.argv[4] != "noenter"))
