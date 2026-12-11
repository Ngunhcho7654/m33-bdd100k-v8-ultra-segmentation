"""Main Window Shell for M33 v8 Ultra SegVision Studio (Zero-CTkCanvas Sidebar, In-Place Win32 DWM & Idle Pre-Warm)."""

import threading
import tkinter as tk

import customtkinter as ctk

from m33.inference.engine import InferenceEngine
from m33.ui.analytics_page import AnalyticsPage, predecode_analytics_charts
from m33.ui.inspect_page import InspectPage
from m33.ui.settings_page import SettingsPage
from m33.ui.theme import COLORS, FastSegmentedBar, resolve_color
from m33.ui.video_page import VideoPage
from m33.ui.win32_fx import apply_win32_window_theme, cleanup_win32_brushes


class M33SegVisionV3App(ctk.CTk):
    """M33 v8 Ultra SegVision Studio — Instant Taskbar restore, zero-blink DWM theme & 60fps scene transitions."""

    _NAV_ITEMS = [
        ("inspect", "🖼  Soi ảnh & Đối chiếu"),
        ("video", "🎬  Video & Webcam EMA"),
        ("analytics", "📊  Báo cáo v8 Ultra & EDA"),
        ("settings", "⚙  Mô hình & Xuất ONNX"),
    ]

    def __init__(self, device: str = "auto", *, enable_prewarm: bool = True):
        super().__init__()
        # Disable CustomTkinter's buggy withdraw()/deiconify() titlebar hack that causes Taskbar blinks!
        self._deactivate_windows_window_header_manipulation = True
        self._theme_mode = "Dark"
        ctk.set_appearance_mode(self._theme_mode)
        ctk.set_default_color_theme("blue")

        self.title("M33 v8 Ultra · SegVision Studio — BDD100K 19-Class 5-Family Ensemble (70,26% mIoU)")
        self.geometry("1460x900")
        self.minsize(1160, 720)
        self.configure(fg_color=COLORS["bg"])

        self.engine = InferenceEngine(device=device, max_cached_models=2)
        self.pages: dict[str, tk.Widget] = {}
        self._predecoded_charts: dict = {}
        self._active_key = ""
        self._hover_nav_key = ""
        self._is_minimized = False
        self._sweep_job: str | None = None
        self._sweep_step = 0
        self._prewarm_queue: list[str] = ["video", "settings", "analytics"] if enable_prewarm else []
        self._prewarm_job: str | None = None

        self._page_factories = {
            "inspect": lambda: InspectPage(self.content, self.engine, self.set_status, on_scene_pulse=self.pulse_transition),
            "video": lambda: VideoPage(self.content, self.engine, self.set_status),
            "analytics": lambda: AnalyticsPage(self.content, self.set_status, predecoded_charts=self._predecoded_charts),
            "settings": lambda: SettingsPage(self.content, self.engine, self.set_status),
        }

        self._build_shell()
        self._bind_shortcuts()
        self._bind_window_state_events()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Sync Win32 DWM titlebar + background brush immediately after realization (in-place, zero blink!)
        self.after(15, self._sync_win32_frame)
        if enable_prewarm:
            threading.Thread(target=self._bg_predecode_charts, daemon=True).start()
            self._prewarm_job = self.after(300, self._idle_prewarm_next)

    def _bg_predecode_charts(self):
        try:
            self._predecoded_charts.update(predecode_analytics_charts())
        except Exception:
            pass

    def _idle_prewarm_next(self):
        self._prewarm_job = None
        if not self._prewarm_queue:
            return
        if self._is_minimized:
            self._prewarm_job = self.after(500, self._idle_prewarm_next)
            return
        insp = self.pages.get("inspect")
        if insp is not None and getattr(insp, "_busy", False):
            self._prewarm_job = self.after(500, self._idle_prewarm_next)
            return

        key = self._prewarm_queue.pop(0)
        if key not in self.pages:
            self.pages[key] = self._page_factories[key]()
        if self._prewarm_queue:
            self._prewarm_job = self.after(200, self._idle_prewarm_next)

    def _build_shell(self):
        m = self._theme_mode
        bg = resolve_color("bg", m)
        side_bg = resolve_color("sidebar", m)
        surf = resolve_color("surface", m)
        bd = resolve_color("border", m)
        card_bg = resolve_color("card", m)
        muted = resolve_color("muted", m)
        acc = resolve_color("accent", m)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)

        # Ultra-Light Native Left Navigation Sidebar (0 CTkCanvas -> < 4 ms Taskbar Restore!)
        self._side = tk.Frame(self, width=212, bg=side_bg, highlightthickness=0, bd=0)
        self._side.grid(row=0, column=0, rowspan=3, sticky="nsew")
        self._side.grid_propagate(False)
        self._side_sep = tk.Frame(self._side, width=1, bg=bd, highlightthickness=0, bd=0)
        self._side_sep.pack(side="right", fill="y")

        self._brand_lbl = tk.Label(
            self._side, text="M33 v8 Ultra", font=("Segoe UI", 16, "bold"), bg=side_bg, fg=acc, anchor="w"
        )
        self._brand_lbl.pack(fill="x", padx=16, pady=(18, 2))
        self._sub_lbl = tk.Label(
            self._side,
            text="BDD100K 19-Class · 70,26% mIoU\n5-Family Ultra HD (9 Models)",
            font=("Segoe UI", 8),
            bg=side_bg,
            fg=muted,
            justify="left",
            anchor="w",
        )
        self._sub_lbl.pack(fill="x", padx=16, pady=(0, 14))

        # Single-Canvas Navigation List (4 tabs + smooth hover + glowing active left pill)
        self._nav_canvas = tk.Canvas(
            self._side, height=len(self._NAV_ITEMS) * 46, bg=side_bg, highlightthickness=0, bd=0, cursor="hand2"
        )
        self._nav_canvas.pack(fill="x", padx=8, pady=(0, 8))
        self._nav_canvas.bind("<Configure>", lambda _e: self._draw_nav())
        self._nav_canvas.bind("<Button-1>", self._on_nav_click)
        self._nav_canvas.bind("<Motion>", self._on_nav_motion)
        self._nav_canvas.bind("<Leave>", self._on_nav_leave)

        # Bottom sidebar: shortcuts hint + Light/Dark FastSegmentedBar
        self._bottom_box = tk.Frame(self._side, bg=side_bg, highlightthickness=0, bd=0)
        self._bottom_box.pack(side="bottom", fill="x", padx=12, pady=14)

        self._hint_card = tk.Frame(self._bottom_box, bg=surf, highlightbackground=bd, highlightthickness=1, bd=0)
        self._hint_card.pack(fill="x", pady=(0, 10))
        self._hint_lbl = tk.Label(
            self._hint_card,
            text="Phím tắt (Soi ảnh)\n← / →  Chuyển ảnh Val\nR  Ngẫu nhiên  ·  Space  Chạy\nEsc  Tắt lọc 1 lớp",
            font=("Segoe UI", 8),
            bg=surf,
            fg=muted,
            justify="left",
            anchor="w",
        )
        self._hint_lbl.pack(fill="x", padx=8, pady=6)

        self._theme_title = tk.Label(self._bottom_box, text="Giao diện:", font=("Segoe UI", 8), bg=side_bg, fg=muted, anchor="w")
        self._theme_title.pack(fill="x", pady=(0, 4))
        self.mode_var = ctk.StringVar(value=self._theme_mode)
        self._theme_seg = FastSegmentedBar(
            self._bottom_box,
            values=["Light", "Dark"],
            variable=self.mode_var,
            command=self._set_theme_mode,
            width=180,
            height=28,
        )
        self._theme_seg.pack(fill="x")

        # 2px Top Scene-Transition Sweep Bar
        self._sweep_canvas = tk.Canvas(self, height=2, highlightthickness=0, bd=0, bg=bg)
        self._sweep_canvas.grid(row=0, column=1, sticky="ew")

        # Content container
        self.content = tk.Frame(self, bg=bg, highlightthickness=0, bd=0)
        self.content.grid(row=1, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        # Status bar
        self._status_bar = tk.Frame(self, height=28, bg=card_bg, highlightthickness=0, bd=0)
        self._status_bar.grid(row=2, column=1, sticky="ew")
        self._status_bar.pack_propagate(False)
        self.status_lbl = tk.Label(
            self._status_bar,
            text=f"Sẵn sàng · Thiết bị: {self.engine.device} · {len(self.engine.specs)} mô hình khả dụng",
            font=("Segoe UI", 9),
            bg=card_bg,
            fg=muted,
            anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=12, pady=4)

        self.show_page("inspect", animate=False)

    # --- Single-Canvas Sidebar Navigation ---
    def _draw_nav(self):
        c = self._nav_canvas
        w = max(160, c.winfo_width() if c.winfo_width() > 20 else 194)
        c.delete("all")
        m = self._theme_mode
        acc = resolve_color("accent", m)
        surf = resolve_color("surface", m)
        txt = resolve_color("text", m)
        row_h = 46

        for i, (key, label) in enumerate(self._NAV_ITEMS):
            y0 = i * row_h + 3
            y1 = (i + 1) * row_h - 3
            is_act = key == self._active_key
            is_hov = key == self._hover_nav_key
            if is_act:
                c.create_rectangle(0, y0 + 5, 4, y1 - 5, fill=acc, outline="")
                c.create_rectangle(8, y0, w - 2, y1, fill=acc, outline="")
                fg = "#ffffff"
            elif is_hov:
                c.create_rectangle(8, y0, w - 2, y1, fill=surf, outline="")
                fg = txt
            else:
                fg = txt
            c.create_text(18, (y0 + y1) * 0.5, text=label, anchor="w", font=("Segoe UI", 9, "bold"), fill=fg)

    def _nav_key_at(self, y: int) -> str:
        idx = y // 46
        return self._NAV_ITEMS[idx][0] if 0 <= idx < len(self._NAV_ITEMS) else ""

    def _on_nav_click(self, event):
        key = self._nav_key_at(event.y)
        if key:
            self.show_page(key)

    def _on_nav_motion(self, event):
        key = self._nav_key_at(event.y)
        if key != self._hover_nav_key:
            self._hover_nav_key = key
            self._draw_nav()

    def _on_nav_leave(self, _e):
        if self._hover_nav_key:
            self._hover_nav_key = ""
            self._draw_nav()

    # --- Smooth 2px Scene Transition Sweep ---
    def pulse_transition(self, color_key: str = "accent"):
        if self._is_minimized:
            return
        if self._sweep_job is not None:
            try:
                self.after_cancel(self._sweep_job)
            except Exception:
                pass
            self._sweep_job = None
        self._sweep_step = 0
        self._sweep_color = resolve_color(color_key, self._theme_mode)
        self._step_sweep()

    def _step_sweep(self):
        c = self._sweep_canvas
        w = max(200, c.winfo_width())
        c.delete("all")
        total_steps = 8
        self._sweep_step += 1
        if self._sweep_step > total_steps:
            self._sweep_job = None
            return
        t = self._sweep_step / total_steps
        eased = 1.0 - (1.0 - t) ** 3
        lead = eased * w
        tail = max(0.0, (eased - 0.38) * w) if t > 0.35 else 0.0
        c.create_rectangle(tail, 0, lead, 2, fill=self._sweep_color, outline="")
        self._sweep_job = self.after(14, self._step_sweep)

    # --- Win32 DWM Frame & Taskbar Minimize/Restore Guard ---
    def _sync_win32_frame(self):
        apply_win32_window_theme(
            self,
            self._theme_mode,
            bg_hex=resolve_color("bg", self._theme_mode),
            caption_hex=resolve_color("sidebar", self._theme_mode),
            border_hex=resolve_color("border", self._theme_mode),
            text_hex=resolve_color("text", self._theme_mode),
        )

    def _bind_window_state_events(self):
        self.bind("<Unmap>", self._on_root_unmap)
        self.bind("<Map>", self._on_root_map)

    def _on_root_unmap(self, event):
        if event.widget is not self:
            return
        try:
            if self.state() == "iconic":
                self._is_minimized = True
        except Exception:
            pass

    def _on_root_map(self, event):
        if event.widget is not self:
            return
        was_min = self._is_minimized
        self._is_minimized = False
        if was_min:
            self.after(20, lambda: self.pulse_transition("emerald"))

    def _set_theme_mode(self, mode: str):
        self._theme_mode = mode
        ctk.set_appearance_mode(mode)
        bg = resolve_color("bg", mode)
        side_bg = resolve_color("sidebar", mode)
        surf = resolve_color("surface", mode)
        bd = resolve_color("border", mode)
        card_bg = resolve_color("card", mode)
        muted = resolve_color("muted", mode)
        acc = resolve_color("accent", mode)

        self._side.configure(bg=side_bg)
        self._side_sep.configure(bg=bd)
        self._brand_lbl.configure(bg=side_bg, fg=acc)
        self._sub_lbl.configure(bg=side_bg, fg=muted)
        self._nav_canvas.configure(bg=side_bg)
        self._draw_nav()
        self._bottom_box.configure(bg=side_bg)
        self._hint_card.configure(bg=surf, highlightbackground=bd)
        self._hint_lbl.configure(bg=surf, fg=muted)
        self._theme_title.configure(bg=side_bg, fg=muted)
        self._theme_seg.apply_theme(mode)

        self._sweep_canvas.configure(bg=bg)
        self.content.configure(bg=bg)
        self._status_bar.configure(bg=card_bg)
        self.status_lbl.configure(bg=card_bg, fg=muted)

        for page in self.pages.values():
            if hasattr(page, "apply_theme"):
                page.apply_theme(mode)
        self._sync_win32_frame()

    def _bind_shortcuts(self):
        for seq in ("<Left>", "<Right>", "<space>", "<Escape>", "<r>", "<R>"):
            self.bind(seq, self._dispatch_key)

    def _dispatch_key(self, event):
        w = self.focus_get()
        if w is not None and w.winfo_class() in ("Entry", "TEntry", "Text"):
            return
        page = self.pages.get(self._active_key)
        if page is not None and hasattr(page, "handle_key"):
            page.handle_key(event.keysym)

    def set_status(self, text: str):
        self.status_lbl.configure(text=text)

    def show_page(self, key: str, *, animate: bool = True):
        if key not in self._page_factories:
            return
        if key == self._active_key and key in self.pages:
            return

        prev_key = self._active_key
        if prev_key and prev_key in self.pages:
            prev_page = self.pages[prev_key]
            if hasattr(prev_page, "on_hide"):
                prev_page.on_hide()
            prev_page.grid_remove()

        if key not in self.pages:
            self.pages[key] = self._page_factories[key]()

        page = self.pages[key]
        page.grid(row=0, column=0, sticky="nsew")
        self._active_key = key
        self._draw_nav()
        if hasattr(page, "on_show"):
            page.on_show()
        if animate:
            self.pulse_transition("accent")

    def _on_close(self):
        for job_attr in ("_prewarm_job", "_sweep_job"):
            job = getattr(self, job_attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
                setattr(self, job_attr, None)
        if "video" in self.pages:
            self.pages["video"].stop_active()
        self.engine.clear_cache()
        cleanup_win32_brushes()
        self.destroy()


def main(smoke_test: bool = False, device: str = "auto") -> int:
    app = M33SegVisionV3App(device=device, enable_prewarm=(not smoke_test))
    if smoke_test:
        app.update_idletasks()
        for k in ("inspect", "video", "analytics", "settings", "inspect"):
            app.show_page(k, animate=False)
            app.update_idletasks()
        app._on_close()
        print("[UI SMOKE TEST] Khởi tạo thành công toàn bộ 4 trang M33 v8 Ultra SegVision Studio!", flush=True)
        return 0
    app.mainloop()
    return 0
