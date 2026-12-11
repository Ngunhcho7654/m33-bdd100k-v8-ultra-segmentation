"""Windows DWM & Win32 native frame/brush synchronization (zero white flash, zero Taskbar blink)."""

import ctypes
import sys
from ctypes import wintypes

_GCLP_HBRBACKGROUND = -10
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_OLD = 19
_DWMWA_BORDER_COLOR = 34
_DWMWA_CAPTION_COLOR = 35
_DWMWA_TEXT_COLOR = 36

_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020

_ACTIVE_BRUSHES: list[int] = []


def _hex_to_colorref(hex_color: str) -> int:
    s = hex_color.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b << 16) | (g << 8) | r


def _set_dwm_attr(dwmapi, hwnd: int, attr: int, value: int) -> None:
    val = ctypes.c_int(value)
    dwmapi.DwmSetWindowAttribute(
        wintypes.HWND(hwnd),
        ctypes.c_uint(attr),
        ctypes.byref(val),
        ctypes.sizeof(val),
    )


def apply_win32_window_theme(root, mode: str, *, bg_hex: str, caption_hex: str, border_hex: str, text_hex: str) -> None:
    """Sync Windows 10/11 DWM titlebar & Win32 class background brush in-place (never withdraws from Taskbar!)."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        dwmapi = ctypes.windll.dwmapi

        set_class_long = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
        set_class_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_class_long.restype = ctypes.c_void_p

        gdi32.CreateSolidBrush.argtypes = [wintypes.DWORD]
        gdi32.CreateSolidBrush.restype = ctypes.c_void_p
        gdi32.DeleteObject.argtypes = [ctypes.c_void_p]

        client_hwnd = int(root.winfo_id())
        top_hwnd = int(user32.GetParent(client_hwnd)) or client_hwnd
        is_dark = 1 if str(mode).lower() == "dark" else 0

        # 1. Native Windows 10/11 Dark/Light titlebar + matched caption & border colors IN-PLACE
        _set_dwm_attr(dwmapi, top_hwnd, _DWMWA_USE_IMMERSIVE_DARK_MODE, is_dark)
        _set_dwm_attr(dwmapi, top_hwnd, _DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, is_dark)
        _set_dwm_attr(dwmapi, top_hwnd, _DWMWA_CAPTION_COLOR, _hex_to_colorref(caption_hex))
        _set_dwm_attr(dwmapi, top_hwnd, _DWMWA_BORDER_COLOR, _hex_to_colorref(border_hex))
        _set_dwm_attr(dwmapi, top_hwnd, _DWMWA_TEXT_COLOR, _hex_to_colorref(text_hex))

        # Repaint non-client frame immediately WITHOUT withdraw()/deiconify() Taskbar blink!
        user32.SetWindowPos(
            wintypes.HWND(top_hwnd),
            None,
            0,
            0,
            0,
            0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
        )

        # 2. Match Win32 class background brush so Taskbar Minimize/Restore & resize NEVER flash white!
        brush = gdi32.CreateSolidBrush(_hex_to_colorref(bg_hex))
        if brush:
            set_class_long(top_hwnd, _GCLP_HBRBACKGROUND, brush)
            if client_hwnd != top_hwnd:
                set_class_long(client_hwnd, _GCLP_HBRBACKGROUND, brush)
            old = list(_ACTIVE_BRUSHES)
            _ACTIVE_BRUSHES.clear()
            _ACTIVE_BRUSHES.append(brush)
            for b in old:
                try:
                    gdi32.DeleteObject(b)
                except Exception:
                    pass
    except Exception:
        pass


def cleanup_win32_brushes() -> None:
    if sys.platform != "win32":
        return
    try:
        gdi32 = ctypes.windll.gdi32
        gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
        for b in _ACTIVE_BRUSHES:
            try:
                gdi32.DeleteObject(b)
            except Exception:
                pass
        _ACTIVE_BRUSHES.clear()
    except Exception:
        pass
