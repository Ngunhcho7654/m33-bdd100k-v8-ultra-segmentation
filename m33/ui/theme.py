"""Shared visual theme, ultra-light native controls (FlatButton, FastSegmentedBar, 1-Canvas Legend) & image helpers."""

import tkinter as tk
from typing import Callable

import customtkinter as ctk
from PIL import Image, ImageTk

from m33.core.labels import CLASSES, CLASSES_VI, PALETTE

COLORS = {
    "bg": ("#f1f5f9", "#0b1120"),
    "sidebar": ("#ffffff", "#0f172a"),
    "card": ("#ffffff", "#162033"),
    "surface": ("#e2e8f0", "#1e293b"),
    "surface_hover": ("#cbd5e1", "#334155"),
    "border": ("#cbd5e1", "#2b3b52"),
    "text": ("#0f172a", "#f8fafc"),
    "muted": ("#64748b", "#94a3b8"),
    "accent": ("#2563eb", "#3b82f6"),
    "accent_hover": ("#1d4ed8", "#2563eb"),
    "accent_soft": ("#dbeafe", "#1e3a5f"),
    "emerald": ("#059669", "#10b981"),
    "emerald_hover": ("#047857", "#059669"),
    "emerald_soft": ("#d1fae5", "#064e3b"),
    "sky": ("#0284c7", "#0284c7"),
    "sky_hover": ("#0369a1", "#0369a1"),
    "amber": ("#d97706", "#f59e0b"),
    "danger": ("#dc2626", "#ef4444"),
    "danger_hover": ("#b91c1c", "#dc2626"),
}


def resolve_color(color_key_or_pair, mode: str | None = None) -> str:
    """Resolve a (light, dark) color pair or COLORS key to a concrete hex string for native tk widgets."""
    val = COLORS.get(color_key_or_pair, color_key_or_pair) if isinstance(color_key_or_pair, str) else color_key_or_pair
    if isinstance(val, (tuple, list)):
        cur = (mode or ctk.get_appearance_mode() or "Dark").lower()
        return val[1] if cur == "dark" else val[0]
    return str(val)


def rgb_to_hex(rgb) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def fit_ctk_image(pil_img: Image.Image, max_w: int, max_h: int, *, fast: bool = False) -> ctk.CTkImage:
    """Resize PIL image preserving aspect ratio and wrap in CTkImage cleanly (optional fast BILINEAR mode)."""
    max_w = max(32, int(max_w))
    max_h = max(32, int(max_h))
    iw, ih = max(1, pil_img.width), max(1, pil_img.height)
    scale = min(max_w / iw, max_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    rgb_img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    if (nw, nh) == (iw, ih):
        resized = rgb_img
    else:
        resample = Image.Resampling.BILINEAR if fast else Image.Resampling.LANCZOS
        resized = rgb_img.resize((nw, nh), resample)
    return ctk.CTkImage(light_image=resized, dark_image=resized, size=(nw, nh))


def fit_photo_image(pil_img: Image.Image, max_w: int, max_h: int, *, fast: bool = False) -> tuple[ImageTk.PhotoImage, int, int]:
    """Ultra-fast native Tk PhotoImage (skips CTkImage scaling wrapper & draws 1:1 crisp pixels)."""
    max_w = max(32, int(max_w))
    max_h = max(32, int(max_h))
    iw, ih = max(1, pil_img.width), max(1, pil_img.height)
    scale = min(max_w / iw, max_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    rgb_img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    if (nw, nh) != (iw, ih):
        resample = Image.Resampling.BILINEAR if fast else Image.Resampling.LANCZOS
        rgb_img = rgb_img.resize((nw, nh), resample)
    return ImageTk.PhotoImage(rgb_img), nw, nh


def fmt_pct_ui(v) -> str:
    return "—" if v is None else f"{100.0 * float(v):.2f}%"


class FlatButton(tk.Label):
    """Zero-CTkCanvas modern flat button with smooth hover & disabled states (~60x faster Win32 repaint than CTkButton)."""

    def __init__(
        self,
        master,
        text: str,
        *,
        command: Callable[[], None] | None = None,
        tone: str = "accent",
        bold: bool = True,
        size: int = 9,
        padx: int = 10,
        pady: int = 4,
        state: str = "normal",
    ):
        self._tone = tone
        self._command = command
        self._state = state
        self._hovered = False
        self._mode = ctk.get_appearance_mode()
        super().__init__(
            master,
            text=text,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            padx=padx,
            pady=pady,
            bd=0,
            highlightthickness=1,
            cursor=("hand2" if state == "normal" else "arrow"),
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)
        self._sync_colors()

    def _palette_for_tone(self) -> tuple[str, str, str, str]:
        m = self._mode
        if self._tone == "emerald":
            return resolve_color("emerald", m), resolve_color("emerald_hover", m), "#ffffff", resolve_color("emerald", m)
        if self._tone == "danger":
            return resolve_color("danger", m), resolve_color("danger_hover", m), "#ffffff", resolve_color("danger", m)
        if self._tone == "sky":
            return resolve_color("sky", m), resolve_color("sky_hover", m), "#ffffff", resolve_color("sky", m)
        if self._tone == "surface":
            return (
                resolve_color("surface", m),
                resolve_color("surface_hover", m),
                resolve_color("text", m),
                resolve_color("border", m),
            )
        return resolve_color("accent", m), resolve_color("accent_hover", m), "#ffffff", resolve_color("accent", m)

    def _sync_colors(self):
        bg, hov, fg, bd = self._palette_for_tone()
        if self._state == "disabled":
            bg_use = resolve_color("surface", self._mode)
            fg_use = resolve_color("muted", self._mode)
            bd_use = resolve_color("border", self._mode)
            cur = "arrow"
        else:
            bg_use = hov if self._hovered else bg
            fg_use = fg
            bd_use = bg_use if self._tone != "surface" else bd
            cur = "hand2"
        super().configure(bg=bg_use, fg=fg_use, highlightbackground=bd_use, cursor=cur)

    def configure(self, cnf=None, **kw):
        if "state" in kw:
            self._state = kw.pop("state")
        if "tone" in kw:
            self._tone = kw.pop("tone")
        if kw or cnf:
            super().configure(cnf, **kw)
        self._sync_colors()

    config = configure

    def apply_theme(self, mode: str | None = None):
        self._mode = mode or ctk.get_appearance_mode()
        self._sync_colors()

    def _on_enter(self, _e):
        if self._state != "disabled":
            self._hovered = True
            self._sync_colors()

    def _on_leave(self, _e):
        if self._hovered:
            self._hovered = False
            self._sync_colors()

    def _on_click(self, event):
        if self._state == "disabled" or self._command is None:
            return
        if 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
            self._command()


class FastSegmentedBar(tk.Canvas):
    """Single-Canvas segmented control (replaces 4-6 CTkCanvases with 1 lightweight Tk Canvas!)."""

    def __init__(
        self,
        master,
        values: list[str],
        *,
        variable: tk.StringVar | None = None,
        command: Callable[[str], None] | None = None,
        width: int | None = None,
        height: int = 28,
        font_size: int = 9,
    ):
        self._values = list(values)
        self._var = variable if variable is not None else tk.StringVar(value=(self._values[0] if self._values else ""))
        self._command = command
        self._font_size = font_size
        self._hover_idx: int = -1
        self._mode = ctk.get_appearance_mode()
        est_w = width if width is not None else max(120, sum(max(44, len(v) * 7 + 18) for v in self._values))
        super().__init__(
            master,
            width=est_w,
            height=height,
            highlightthickness=1,
            bd=0,
            cursor="hand2",
            bg=resolve_color("surface", self._mode),
            highlightbackground=resolve_color("border", self._mode),
        )
        self._bounds: list[tuple[float, float]] = []
        self._trace_id = self._var.trace_add("write", lambda *_: self._redraw())
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._on_click)
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self._redraw()

    def _compute_bounds(self, total_w: int) -> list[tuple[float, float]]:
        weights = [max(4.0, len(v) + 2.4) for v in self._values]
        s = sum(weights) or 1.0
        out = []
        x = 0.0
        for wt in weights:
            nx = x + total_w * (wt / s)
            out.append((x, nx))
            x = nx
        return out

    def _hit_idx(self, x: int) -> int:
        for i, (x0, x1) in enumerate(self._bounds):
            if x0 <= x <= x1:
                return i
        return -1

    def _on_click(self, event):
        idx = self._hit_idx(event.x)
        if 0 <= idx < len(self._values):
            val = self._values[idx]
            if self._var.get() != val:
                self._var.set(val)
                if self._command is not None:
                    self._command(val)

    def _on_motion(self, event):
        idx = self._hit_idx(event.x)
        if idx != self._hover_idx:
            self._hover_idx = idx
            self._redraw()

    def _on_leave(self, _e):
        if self._hover_idx != -1:
            self._hover_idx = -1
            self._redraw()

    def apply_theme(self, mode: str | None = None):
        self._mode = mode or ctk.get_appearance_mode()
        self.configure(
            bg=resolve_color("surface", self._mode),
            highlightbackground=resolve_color("border", self._mode),
        )
        self._redraw()

    def _redraw(self):
        w = max(80, self.winfo_width() if self.winfo_width() > 20 else int(self["width"]))
        h = max(22, self.winfo_height() if self.winfo_height() > 10 else int(self["height"]))
        self.delete("all")
        self._bounds = self._compute_bounds(w)
        cur = self._var.get()
        mode = self._mode
        acc = resolve_color("accent", mode)
        hov = resolve_color("surface_hover", mode)
        txt = resolve_color("text", mode)

        for i, (val, (x0, x1)) in enumerate(zip(self._values, self._bounds)):
            is_act = val == cur
            if is_act:
                self.create_rectangle(x0 + 2, 2, x1 - 2, h - 2, fill=acc, outline="")
                fg = "#ffffff"
                fnt = ("Segoe UI", self._font_size, "bold")
            else:
                if i == self._hover_idx:
                    self.create_rectangle(x0 + 2, 2, x1 - 2, h - 2, fill=hov, outline="")
                fg = txt
                fnt = ("Segoe UI", self._font_size)
            self.create_text((x0 + x1) * 0.5, h * 0.5, text=val, font=fnt, fill=fg)


class PaletteLegendBar(tk.Frame):
    """Single-Canvas interactive 19-class legend (0 CTkCanvas, 1 lightweight Tk Canvas!)."""

    _COLS = 7
    _ROWS = 3

    def __init__(self, master, on_select: Callable[[int | None], None] | None = None):
        self._mode = ctk.get_appearance_mode()
        super().__init__(
            master,
            bg=resolve_color("card", self._mode),
            highlightbackground=resolve_color("border", self._mode),
            highlightthickness=1,
            bd=0,
        )
        self._on_select = on_select
        self._active_cid: int | None = None
        self._hover_cid: int | None = None
        self._last_w: int = 0
        self._labels_text = [f"{i:02d} {n} ({CLASSES_VI[n]})" for i, n in enumerate(CLASSES)]
        self._hex_palette = [rgb_to_hex(PALETTE[i]) for i in range(len(CLASSES))]

        self._canvas = tk.Canvas(
            self,
            height=72,
            highlightthickness=0,
            bd=0,
            bg=resolve_color("card", self._mode),
            cursor=("hand2" if on_select is not None else ""),
        )
        self._canvas.pack(fill="x", padx=6, pady=4)
        self._canvas.bind("<Configure>", self._on_configure)
        if on_select is not None:
            self._canvas.bind("<Button-1>", self._on_click)
            self._canvas.bind("<Motion>", self._on_motion)
            self._canvas.bind("<Leave>", self._on_leave)

    def _hit_test(self, x: int, y: int) -> int | None:
        w = max(1, self._canvas.winfo_width())
        h = max(1, self._canvas.winfo_height())
        col = min(self._COLS - 1, max(0, int(x * self._COLS / w)))
        row = min(self._ROWS - 1, max(0, int(y * self._ROWS / h)))
        idx = row * self._COLS + col
        return idx if idx < len(CLASSES) else -1

    def _on_click(self, event):
        hit = self._hit_test(event.x, event.y)
        if hit == -1:
            if self._active_cid is not None:
                self.set_active(None)
                if self._on_select is not None:
                    self._on_select(None)
        elif hit is not None:
            new_cid = None if self._active_cid == hit else hit
            self.set_active(new_cid)
            if self._on_select is not None:
                self._on_select(new_cid)

    def _on_motion(self, event):
        hit = self._hit_test(event.x, event.y)
        if hit != self._hover_cid:
            self._hover_cid = hit
            self._redraw()

    def _on_leave(self, _event):
        if self._hover_cid is not None:
            self._hover_cid = None
            self._redraw()

    def _on_configure(self, event):
        w = int(event.width)
        if abs(w - self._last_w) >= 8:
            self._last_w = w
            self._redraw()

    def apply_theme(self, mode: str | None = None):
        self._mode = mode or ctk.get_appearance_mode()
        self.configure(
            bg=resolve_color("card", self._mode),
            highlightbackground=resolve_color("border", self._mode),
        )
        self._canvas.configure(bg=resolve_color("card", self._mode))
        self._redraw()

    def set_active(self, cid: int | None):
        if self._active_cid == cid:
            return
        self._active_cid = cid
        self._redraw()

    def _redraw(self):
        c = self._canvas
        w = max(280, c.winfo_width() if c.winfo_width() > 20 else 1080)
        h = max(60, c.winfo_height() if c.winfo_height() > 20 else 72)
        c.delete("all")

        mode = self._mode
        bg_surf = resolve_color("surface", mode)
        bg_soft = resolve_color("accent_soft", mode)
        fg_text = resolve_color("text", mode)
        fg_muted = resolve_color("muted", mode)
        fg_accent = resolve_color("accent", mode)
        bd_col = resolve_color("border", mode)

        cw = w / self._COLS
        rh = h / self._ROWS
        font_norm = ("Segoe UI", 9)
        font_bold = ("Segoe UI", 9, "bold")
        max_chars = max(12, int((cw - 24) / 6.2))

        for idx in range(len(CLASSES)):
            r, col = divmod(idx, self._COLS)
            x0, y0 = col * cw + 2, r * rh + 2
            x1, y1 = (col + 1) * cw - 2, (r + 1) * rh - 2
            is_act = self._active_cid == idx
            is_hov = self._hover_cid == idx
            if is_act:
                c.create_rectangle(x0, y0, x1, y1, fill=bg_soft, outline=fg_accent, width=1)
            elif is_hov:
                c.create_rectangle(x0, y0, x1, y1, fill=bg_surf, outline=bd_col, width=1)

            sy = (y0 + y1) * 0.5
            c.create_rectangle(x0 + 5, sy - 5, x0 + 15, sy + 5, fill=self._hex_palette[idx], outline="")
            txt = self._labels_text[idx]
            if len(txt) > max_chars:
                txt = txt[: max_chars - 1] + "…"
            c.create_text(
                x0 + 20,
                sy,
                text=txt,
                anchor="w",
                font=(font_bold if is_act else font_norm),
                fill=(fg_accent if is_act else fg_text),
            )

        bx0, by0 = 5 * cw + 2, 2 * rh + 2
        bx1, by1 = 7 * cw - 2, 3 * rh - 2
        if self._active_cid is not None:
            c.create_rectangle(bx0, by0, bx1, by1, fill=fg_accent, outline=fg_accent, width=1)
            btn_txt = f"✕ Tắt lọc: {CLASSES[self._active_cid]} (Esc)"
            btn_fg = "#ffffff"
        else:
            fill_b = bd_col if self._hover_cid == -1 else bg_surf
            c.create_rectangle(bx0, by0, bx1, by1, fill=fill_b, outline=bd_col, width=1)
            btn_txt = "✦ Click lớp bất kỳ để soi riêng"
            btn_fg = fg_muted
        c.create_text((bx0 + bx1) * 0.5, (by0 + by1) * 0.5, text=btn_txt, font=font_bold, fill=btn_fg)


def build_palette_legend(parent, on_select: Callable[[int | None], None] | None = None) -> PaletteLegendBar:
    """Build compact single-canvas interactive 19-class BDD100K color legend strip."""
    return PaletteLegendBar(parent, on_select=on_select)
