"""Inspect & Compare Page: Ultra-Light Native Canvas UI, 60fps 3-Level Cache, Val Prefetch & Interactive A|B Curtain."""

from collections import OrderedDict
import random
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from m33.core.config import read_json, resolve_path
from m33.core.ego_filter import apply_ego_hood_filter
from m33.core.labels import CLASSES, CLASSES_VI
from m33.data.dataset import open_image, read_mask
from m33.data.tags import load_condition_tags
from m33.inference.engine import (
    InferenceEngine,
    compose_comparison_panel,
    evaluate_prediction_vs_gt,
    mask_class_coverage,
    render_color_mask,
    render_diff_map,
    render_error_map,
    render_overlay,
    render_overlay_np,
    render_split_comparison,
)
from m33.ui.theme import COLORS, FastSegmentedBar, FlatButton, PaletteLegendBar, fit_photo_image, fmt_pct_ui, resolve_color, rgb_to_hex

EGO_MODE_MAP = {
    "Tắt": "off",
    "Tự động": "auto",
    "Cắt đáy": "manual",
}


class InspectPage(tk.Frame):
    """High-FPS semantic segmentation inspector with single-canvas KPI/class bars, A|B wipe & Val prefetch."""

    def __init__(self, master, engine: InferenceEngine, status_cb, *, on_scene_pulse=None):
        self._mode = ctk.get_appearance_mode()
        super().__init__(master, bg=resolve_color("bg", self._mode), highlightthickness=0, bd=0)
        self.engine = engine
        self.status_cb = status_cb
        self._on_scene_pulse = on_scene_pulse

        self.val_rows = self._load_val_rows()
        self.tags_map = self._load_tags()
        self.filtered_rows = list(self.val_rows)
        self.cur_idx = 0

        self.current_image: Image.Image | None = None
        self._current_rgb: np.ndarray | None = None
        self.current_gt: np.ndarray | None = None
        self.current_label: str = ""
        self.res_primary = None
        self.res_compare = None
        self._last_ego_hidden_pct: float = 0.0
        self._busy = False
        self._req_id: int = 0

        # Thread-safe LRU cache (10 Val images + GT) + background neighbor prefetcher -> instant <- / -> flipping!
        self._val_cache_lock = threading.Lock()
        self._val_img_cache: OrderedDict[str, tuple[Image.Image, np.ndarray, np.ndarray]] = OrderedDict()

        # Interactive states & 3-level performance caches
        self._spotlight_class: int | None = None
        self._split_ratio: float = 0.50
        self._gt_eval_cache: tuple[dict | None, dict | None] = (None, None)
        self._ego_cache: dict[tuple[str, float], tuple[np.ndarray | None, float, np.ndarray | None]] = {}
        self._scaled_cache: dict[tuple, dict] = {}
        self._split_pair_cache: tuple[tuple | None, np.ndarray | None, np.ndarray | None, str, str] = (
            None,
            None,
            None,
            "",
            "",
        )
        self._base_photo_cache: tuple[tuple | None, ImageTk.PhotoImage | None] = (None, None)

        # Compact single-canvas right sidebar states
        self._kpi_values: tuple[str, str, str, str] = ("—", "—", "—", "emerald")
        self._cov_items: list[dict] = []
        self._cov_hover_idx: int = -1
        self._cov_scroll_offset: int = 0

        # Persistent PhotoImage refs & debounce timers
        self._slot_img_refs: list[ImageTk.PhotoImage | None] = [None, None, None, None]
        self._split_img_ref: ImageTk.PhotoImage | None = None
        self._split_canvas_w: int = 900
        self._stage_size: tuple[int, int] = (1080, 560)
        self._resize_job: str | None = None
        self._slider_job: str | None = None
        self._ego_job: str | None = None
        self._split_job: str | None = None
        self._active_stage_mode: str = ""

        self.specs = self.engine.available_specs()
        self.key_by_label = {s.display_name: s.key for s in self.specs}
        self.model_labels = list(self.key_by_label.keys())

        self._build_ui()
        if self.filtered_rows:
            self._load_val_index(0, auto_run=False, pulse=False)

    def _load_val_rows(self):
        # 1. Prefer full 998 locked BDD100K 10K Val if dataset is present locally
        p = resolve_path("data/splits/bdd10k_val_locked.json")
        if p.is_file():
            try:
                data = read_json(p)
                rows = list(data.get("dev_rows", [])) + list(data.get("eval_rows", []))
                if rows and resolve_path(rows[0]["image"]).is_file():
                    self._using_demo_bundle = False
                    return rows
            except Exception:
                pass
        # 2. Zero-Setup fallback: use bundled 8 diverse Val scenes + GT masks in assets/demo_samples/
        demo_p = resolve_path("assets/demo_samples/manifest.json")
        if demo_p.is_file():
            try:
                d = read_json(demo_p)
                rows = list(d.get("samples", []))
                if rows and resolve_path(rows[0]["image"]).is_file():
                    self._using_demo_bundle = True
                    return rows
            except Exception:
                pass
        self._using_demo_bundle = False
        return []

    def _load_tags(self):
        p = resolve_path("data/metadata/val10k_tags.csv")
        if p.is_file():
            return load_condition_tags(p)
        demo_p = resolve_path("assets/demo_samples/manifest.json")
        if demo_p.is_file():
            try:
                return {
                    r["id"]: {
                        "timeofday": r.get("timeofday", "?"),
                        "weather": r.get("weather", "?"),
                        "surface": r.get("surface", "?"),
                    }
                    for r in read_json(demo_p).get("samples", [])
                }
            except Exception:
                return {}
        return {}

    def _invalidate_caches(self, *, clear_gt_eval: bool = False):
        self._ego_cache.clear()
        self._scaled_cache.clear()
        self._split_pair_cache = (None, None, None, "", "")
        self._base_photo_cache = (None, None)
        if clear_gt_eval:
            self._gt_eval_cache = (None, None)

    def _read_val_row_cached(self, row: dict) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        rid = row["id"]
        with self._val_cache_lock:
            hit = self._val_img_cache.get(rid)
            if hit is not None:
                self._val_img_cache.move_to_end(rid)
                return hit
        img = open_image(resolve_path(row["image"]))
        rgb = np.asarray(img, dtype=np.uint8)
        gt = read_mask(resolve_path(row["mask"]), img.size)
        val = (img, rgb, gt)
        with self._val_cache_lock:
            self._val_img_cache[rid] = val
            self._val_img_cache.move_to_end(rid)
            while len(self._val_img_cache) > 10:
                self._val_img_cache.popitem(last=False)
        return val

    def _prefetch_neighbors(self, idx: int):
        if len(self.filtered_rows) <= 1:
            return
        targets = [
            self.filtered_rows[(idx + 1) % len(self.filtered_rows)],
            self.filtered_rows[(idx - 1) % len(self.filtered_rows)],
        ]

        def _bg():
            for row in targets:
                try:
                    self._read_val_row_cached(row)
                except Exception:
                    pass

        threading.Thread(target=_bg, daemon=True).start()

    def _build_ui(self):
        mode = self._mode
        bg_col = resolve_color("bg", mode)
        card_col = resolve_color("card", mode)
        bd_col = resolve_color("border", mode)
        txt_col = resolve_color("text", mode)
        muted_col = resolve_color("muted", mode)

        # Compact 3-row toolbar (native bordered tk.Frame -> 0 full-width CTkCanvas!)
        self._top_card = tk.Frame(self, bg=card_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
        self._top_card.pack(fill="x", padx=10, pady=(6, 6))
        top = self._top_card

        # Row 1: Wider model selectors + TTA + Run & Export
        row1 = tk.Frame(top, bg=card_col, highlightthickness=0, bd=0)
        row1.pack(fill="x", padx=10, pady=(8, 4))
        self._native_card_frames: list[tk.Frame] = [row1]
        self._native_bordered_cards: list[tk.Frame] = [top]
        self._native_card_labels: list[tuple[tk.Label, str]] = []
        self._flat_buttons: list[FlatButton] = []
        self._seg_bars: list[FastSegmentedBar] = []

        def _mk_lbl(parent, text, *, bold=False, color_key="text", size=9, width=0, anchor="w"):
            lb = tk.Label(
                parent,
                text=text,
                font=("Segoe UI", size, "bold" if bold else "normal"),
                bg=card_col,
                fg=resolve_color(color_key, mode),
                anchor=anchor,
                width=width,
            )
            self._native_card_labels.append((lb, color_key))
            return lb

        def _mk_btn(parent, text, cmd, *, tone="accent", padx=10, pady=4):
            b = FlatButton(parent, text, command=cmd, tone=tone, padx=padx, pady=pady)
            self._flat_buttons.append(b)
            return b

        def _mk_seg(parent, values, var, *, command=None, width=None):
            s = FastSegmentedBar(parent, values, variable=var, command=command, width=width, height=26)
            self._seg_bars.append(s)
            return s

        _mk_lbl(row1, "Chính:", bold=True).pack(side="left", padx=(0, 4))
        self.primary_var = ctk.StringVar(value=self.model_labels[0] if self.model_labels else "")
        self.primary_cb = ctk.CTkComboBox(row1, values=self.model_labels, variable=self.primary_var, width=305, state="readonly")
        self.primary_cb.pack(side="left", padx=(0, 8))

        _mk_lbl(row1, "Đối chiếu:", bold=True).pack(side="left", padx=(0, 4))
        cmp_opts = ["(Không đối chiếu)"] + self.model_labels
        default_cmp = next((lbl for lbl in self.model_labels if "Baseline" in lbl), "(Không đối chiếu)")
        self.compare_var = ctk.StringVar(value=default_cmp)
        self.compare_cb = ctk.CTkComboBox(row1, values=cmp_opts, variable=self.compare_var, width=245, state="readonly")
        self.compare_cb.pack(side="left", padx=(0, 8))

        _mk_lbl(row1, "TTA:", bold=True).pack(side="left", padx=(0, 4))
        self.tta_var = ctk.StringVar(value="single")
        _mk_seg(row1, ["single", "flip", "ms", "adaptive_ms"], self.tta_var, width=225).pack(side="left")

        self.run_btn = _mk_btn(row1, "▶ Chạy suy luận", self._run_inference, tone="emerald", padx=12)
        self.run_btn.pack(side="right", padx=(6, 0))
        _mk_btn(row1, "💾 Lưu PNG", self._export_panel, tone="accent", padx=10).pack(side="right", padx=(4, 0))

        # Row 2: Image source + Val navigation + Auto-run + View mode + Opacity
        row2 = tk.Frame(top, bg=card_col, highlightthickness=0, bd=0)
        row2.pack(fill="x", padx=10, pady=(3, 4))
        self._native_card_frames.append(row2)

        _mk_btn(row2, "Mở ảnh…", self._open_local_image, tone="accent", padx=9).pack(side="left", padx=(0, 5))

        all_lbl = f"Tất cả ({len(self.val_rows)})"
        self.filter_var = ctk.StringVar(value=all_lbl)
        self.filter_cb = ctk.CTkComboBox(
            row2,
            values=[all_lbl, "Ban đêm (night)", "Trời mưa (rainy)", "Có tuyết (snowy)", "Hoàng hôn (other)", "Ban ngày (day)"],
            variable=self.filter_var,
            width=136,
            state="readonly",
            command=self._apply_val_filter,
        )
        self.filter_cb.pack(side="left", padx=(0, 4))
        _mk_btn(row2, "◀", lambda: self._step_val(-1), tone="surface", padx=8).pack(side="left", padx=1)
        _mk_btn(row2, "Ngẫu nhiên", self._random_val, tone="surface", padx=9).pack(side="left", padx=2)
        _mk_btn(row2, "▶", lambda: self._step_val(1), tone="surface", padx=8).pack(side="left", padx=(1, 6))

        self.autorun_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(row2, text="Tự chạy", variable=self.autorun_var, width=68, checkbox_width=16, checkbox_height=16, font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 6))

        self.view_var = ctk.StringVar(value="Overlay")
        _mk_seg(
            row2,
            ["Overlay", "Kéo rèm A|B", "Mask màu", "Lỗi GT", "Khác biệt A→B"],
            self.view_var,
            command=self._on_view_mode_change,
            width=375,
        ).pack(side="left", padx=(0, 8))

        _mk_lbl(row2, "Độ phủ:").pack(side="left", padx=(0, 3))
        self.opacity_var = ctk.DoubleVar(value=0.50)
        self.opacity_lbl = _mk_lbl(row2, "50%", bold=True, width=4, anchor="e")
        self.opacity_lbl.pack(side="left")
        ctk.CTkSlider(row2, from_=0.0, to=1.0, variable=self.opacity_var, width=82, command=self._on_opacity_change).pack(side="left")

        # Row 3: Smart Ego-Vehicle Hood Filter
        row3 = tk.Frame(top, bg=card_col, highlightthickness=0, bd=0)
        row3.pack(fill="x", padx=10, pady=(2, 6))
        self._native_card_frames.append(row3)

        _mk_lbl(row3, "Ẩn mũi xe:", bold=True).pack(side="left", padx=(0, 6))
        self.ego_mode_var = ctk.StringVar(value="Tự động")
        _mk_seg(row3, ["Tắt", "Tự động", "Cắt đáy"], self.ego_mode_var, command=self._on_ego_mode_change, width=195).pack(side="left", padx=(0, 10))

        _mk_lbl(row3, "Đáy:").pack(side="left", padx=(0, 3))
        self.ego_pct_var = ctk.DoubleVar(value=14.0)
        self.ego_pct_lbl = _mk_lbl(row3, "14%", bold=True, width=4, anchor="e")
        self.ego_pct_lbl.pack(side="left")
        ctk.CTkSlider(
            row3, from_=4.0, to=28.0, number_of_steps=24, variable=self.ego_pct_var, width=92, command=self._on_ego_pct_change
        ).pack(side="left", padx=(2, 12))

        self.ego_info_lbl = _mk_lbl(
            row3,
            "Tự động nhận diện & ẩn vùng mũi xe/táp-lô (mIoU GT luôn tính trên mask gốc)",
            color_key="muted",
        )
        self.ego_info_lbl.pack(side="left", fill="x", expand=True)

        # Slim indeterminate loading indicator bar (shown only while inferring)
        self.load_bar = ctk.CTkProgressBar(top, height=4, mode="indeterminate", progress_color=COLORS["emerald"])

        # Main visual split (plain tk.Frame container -> 0 extra CTkCanvas!)
        self._body = tk.Frame(self, bg=bg_col, highlightthickness=0, bd=0)
        self._body.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self._body.grid_columnconfigure(0, weight=1)
        self._body.grid_columnconfigure(1, weight=0)
        self._body.grid_rowconfigure(0, weight=1)

        self.visual_card = tk.Frame(self._body, bg=card_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
        self.visual_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._native_bordered_cards.append(self.visual_card)

        head_bar = tk.Frame(self.visual_card, bg=card_col, highlightthickness=0, bd=0)
        head_bar.pack(fill="x", padx=12, pady=(7, 3))
        self._native_card_frames.append(head_bar)

        self.visual_title = _mk_lbl(
            head_bar, "Chọn ảnh Val hoặc mở ảnh ngoài rồi nhấn ▶ Chạy suy luận", bold=True, size=9
        )
        self.visual_title.pack(side="left", fill="x", expand=True)
        self.spotlight_pill = _mk_lbl(head_bar, "", bold=True, color_key="accent", size=9, anchor="e")
        self.spotlight_pill.pack(side="right", padx=(8, 0))

        # Plain native tk stage (0 CTkCanvas, zero scroll overhead!)
        self.stage = tk.Frame(self.visual_card, bg=card_col, highlightthickness=0, bd=0)
        self.stage.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.stage.grid_columnconfigure(0, weight=1)
        self.stage.grid_rowconfigure(0, weight=1)
        self.stage.bind("<Configure>", self._on_stage_configure)
        self._native_card_frames.append(self.stage)

        # Persistent 4-Slot Native Grid (0 CTkCanvas -> lightning-fast Win32 Taskbar restore & 60fps updates!)
        self.grid_frame = tk.Frame(self.stage, bg=card_col, highlightthickness=0, bd=0)
        self._native_card_frames.append(self.grid_frame)
        self._slots: list[tuple[tk.Frame, tk.Label, tk.Label]] = []
        for _ in range(4):
            cell = tk.Frame(self.grid_frame, bg=bg_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
            t_lbl = tk.Label(cell, text="", font=("Segoe UI", 9, "bold"), bg=bg_col, fg=txt_col, anchor="w")
            t_lbl.pack(fill="x", padx=8, pady=(4, 2))
            i_lbl = tk.Label(cell, text="", bg=bg_col, bd=0, highlightthickness=0)
            i_lbl.pack(fill="both", expand=True, padx=4, pady=(0, 4))
            self._slots.append((cell, t_lbl, i_lbl))

        # Persistent Full-Canvas Interactive A|B Split Curtain View (native tk.Frame + tk.Label)
        self.split_frame = tk.Frame(self.stage, bg=bg_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
        self.split_header = tk.Label(
            self.split_frame,
            text="Kéo trực tiếp trên ảnh hoặc thanh trượt bên dưới để so sánh A | B",
            font=("Segoe UI", 9, "bold"),
            bg=bg_col,
            fg=muted_col,
            anchor="w",
        )
        self.split_header.pack(fill="x", padx=10, pady=(6, 2))
        self.split_img_lbl = tk.Label(self.split_frame, text="", bg=bg_col, cursor="sb_h_double_arrow", bd=0, highlightthickness=0)
        self.split_img_lbl.pack(fill="both", expand=True, padx=6, pady=2)
        self.split_img_lbl.bind("<Button-1>", self._on_split_drag)
        self.split_img_lbl.bind("<B1-Motion>", self._on_split_drag)

        self._split_ctrl = tk.Frame(self.split_frame, bg=bg_col, highlightthickness=0, bd=0)
        self._split_ctrl.pack(fill="x", padx=14, pady=(2, 8))
        self.split_left_lbl = tk.Label(self._split_ctrl, text="◀ Trái (A)", font=("Segoe UI", 9, "bold"), bg=bg_col, fg=muted_col)
        self.split_left_lbl.pack(side="left", padx=(0, 8))
        self.split_var = ctk.DoubleVar(value=0.50)
        self.split_slider = ctk.CTkSlider(self._split_ctrl, from_=0.02, to=0.98, variable=self.split_var, command=self._on_split_slider)
        self.split_slider.pack(side="left", fill="x", expand=True)
        self.split_right_lbl = tk.Label(
            self._split_ctrl, text="Phải (B) ▶", font=("Segoe UI", 9, "bold"), bg=bg_col, fg=resolve_color("emerald", mode)
        )
        self.split_right_lbl.pack(side="right", padx=(8, 0))

        # Right metrics sidebar (fixed 300px, native bordered card -> 0 CTkCanvas!)
        info_card = tk.Frame(self._body, bg=card_col, highlightbackground=bd_col, highlightthickness=1, bd=0, width=300)
        info_card.grid(row=0, column=1, sticky="nsew")
        info_card.grid_propagate(False)
        self._native_bordered_cards.append(info_card)

        _mk_lbl(info_card, "Chỉ số & Phân bố lớp", bold=True, size=10).pack(anchor="w", padx=12, pady=(9, 6))

        # Single-Canvas 3-KPI Card Strip (replaces 9 CTk widgets with 1 lightweight Tk Canvas!)
        self._kpi_canvas = tk.Canvas(info_card, height=58, bg=card_col, highlightthickness=0, bd=0)
        self._kpi_canvas.pack(fill="x", padx=10, pady=(0, 6))
        self._kpi_canvas.bind("<Configure>", lambda _e: self._draw_kpi_canvas())

        self.metrics_lbl = tk.Label(
            info_card,
            text="Nhấn ▶ Chạy suy luận (hoặc Space) để xem chỉ số & so sánh 2 mô hình.",
            justify="left",
            anchor="nw",
            font=("Segoe UI", 9),
            bg=card_col,
            fg=muted_col,
            wraplength=274,
        )
        self.metrics_lbl.pack(fill="x", padx=12, pady=(0, 6))

        _mk_lbl(info_card, "Phân bố pixel & IoU từng lớp (click để soi riêng):", bold=True, color_key="muted", size=8).pack(
            fill="x", padx=12, pady=(0, 4)
        )

        # Single-Canvas Interactive Class Progress Bars (replaces 84 CTk widgets + CTkScrollableFrame!)
        self._cov_canvas = tk.Canvas(info_card, bg=card_col, highlightthickness=0, bd=0, cursor="hand2")
        self._cov_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self._cov_canvas.bind("<Configure>", lambda _e: self._draw_cov_canvas())
        self._cov_canvas.bind("<Button-1>", self._on_cov_canvas_click)
        self._cov_canvas.bind("<Motion>", self._on_cov_canvas_motion)
        self._cov_canvas.bind("<Leave>", self._on_cov_canvas_leave)
        self._cov_canvas.bind("<MouseWheel>", self._on_cov_canvas_wheel)

        # Single-Canvas Interactive 19-Class Bottom Legend
        self.legend = PaletteLegendBar(self, on_select=self._set_spotlight)
        self.legend.pack(fill="x", padx=10, pady=(0, 8))

    # --- Theme Sync for All Native Tk Widgets (< 2 ms!) ---
    def apply_theme(self, mode: str):
        self._mode = mode
        bg_col = resolve_color("bg", mode)
        card_col = resolve_color("card", mode)
        bd_col = resolve_color("border", mode)
        txt_col = resolve_color("text", mode)
        muted_col = resolve_color("muted", mode)

        self.configure(bg=bg_col)
        self._body.configure(bg=bg_col)
        for c in self._native_bordered_cards:
            c.configure(bg=card_col, highlightbackground=bd_col)
        for f in self._native_card_frames:
            f.configure(bg=card_col)
        for lb, ckey in self._native_card_labels:
            lb.configure(bg=card_col, fg=resolve_color(ckey, mode))
        for b in self._flat_buttons:
            b.apply_theme(mode)
        for s in self._seg_bars:
            s.apply_theme(mode)

        for cell, t_lbl, i_lbl in self._slots:
            cell.configure(bg=bg_col, highlightbackground=bd_col)
            t_lbl.configure(bg=bg_col, fg=txt_col)
            i_lbl.configure(bg=bg_col)

        self.split_frame.configure(bg=bg_col, highlightbackground=bd_col)
        self.split_header.configure(bg=bg_col, fg=muted_col)
        self.split_img_lbl.configure(bg=bg_col)
        self._split_ctrl.configure(bg=bg_col)
        self.split_left_lbl.configure(bg=bg_col, fg=muted_col)
        self.split_right_lbl.configure(bg=bg_col, fg=resolve_color("emerald", mode))

        self.metrics_lbl.configure(bg=card_col, fg=(txt_col if self.res_primary is not None else muted_col))
        self._kpi_canvas.configure(bg=card_col)
        self._cov_canvas.configure(bg=card_col)
        self._draw_kpi_canvas()
        self._draw_cov_canvas()
        self.legend.apply_theme(mode)

    # --- Single-Canvas KPI & Class Bar Renderers (< 1 ms each!) ---
    def _draw_kpi_canvas(self):
        c = self._kpi_canvas
        w = max(240, c.winfo_width() if c.winfo_width() > 20 else 280)
        h = max(48, c.winfo_height() if c.winfo_height() > 20 else 58)
        c.delete("all")

        mode = self._mode
        surf = resolve_color("surface", mode)
        bd = resolve_color("border", mode)
        muted = resolve_color("muted", mode)
        v0, v1, v2, d_col_key = self._kpi_values
        items = [
            ("mIoU Chính", v0, resolve_color("accent", mode) if v0 not in ("—", "No GT") else muted),
            ("Đối chiếu", v1, resolve_color("text", mode)),
            ("Δ Tăng", v2, resolve_color(d_col_key, mode)),
        ]
        gap = 5
        cw = (w - gap * 2) / 3.0
        for i, (title, val, col) in enumerate(items):
            x0 = i * (cw + gap)
            x1 = x0 + cw
            c.create_rectangle(x0, 1, x1, h - 1, fill=surf, outline=bd, width=1)
            c.create_text(x0 + 7, 13, text=title, anchor="w", font=("Segoe UI", 8), fill=muted)
            c.create_text(x0 + 7, 36, text=val, anchor="w", font=("Segoe UI", 12, "bold"), fill=col)

    def _draw_cov_canvas(self):
        c = self._cov_canvas
        w = max(240, c.winfo_width() if c.winfo_width() > 20 else 280)
        h = max(120, c.winfo_height() if c.winfo_height() > 20 else 360)
        c.delete("all")

        mode = self._mode
        if not self._cov_items:
            return
        surf = resolve_color("surface", mode)
        soft = resolve_color("accent_soft", mode)
        acc = resolve_color("accent", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)

        row_h = 30
        max_visible = max(1, h // row_h)
        max_off = max(0, len(self._cov_items) - max_visible)
        self._cov_scroll_offset = max(0, min(self._cov_scroll_offset, max_off))
        max_pct = max([it["pct"] for it in self._cov_items] or [1.0])

        visible = self._cov_items[self._cov_scroll_offset : self._cov_scroll_offset + max_visible]
        for vis_i, item in enumerate(visible):
            real_i = self._cov_scroll_offset + vis_i
            y0 = vis_i * row_h + 1
            y1 = y0 + row_h - 3
            cid = item["id"]
            is_spot = cid == self._spotlight_class
            is_hov = real_i == self._cov_hover_idx

            if is_spot:
                c.create_rectangle(1, y0, w - 2, y1, fill=soft, outline=acc, width=1)
            elif is_hov:
                c.create_rectangle(1, y0, w - 2, y1, fill=surf, outline=bd, width=1)

            hex_c = item["hex"]
            c.create_rectangle(6, y0 + 5, 16, y0 + 15, fill=hex_c, outline="")
            c.create_text(21, y0 + 10, text=item["label"], anchor="w", font=("Segoe UI", 8, "bold" if is_spot else "normal"), fill=(acc if is_spot else txt))
            c.create_text(w - 6, y0 + 10, text=item["stat"], anchor="e", font=("Segoe UI", 8, "bold"), fill=txt)

            # Proportional colored progress bar
            bx0, bx1, by0, by1 = 6, w - 6, y0 + 19, y0 + 24
            c.create_rectangle(bx0, by0, bx1, by1, fill=bd, outline="")
            frac = min(1.0, max(0.03, item["pct"] / max(1.0, max_pct)))
            c.create_rectangle(bx0, by0, bx0 + (bx1 - bx0) * frac, by1, fill=hex_c, outline="")

    def _cov_hit_index(self, y: int) -> int:
        row_h = 30
        idx = self._cov_scroll_offset + (y // row_h)
        return idx if 0 <= idx < len(self._cov_items) else -1

    def _on_cov_canvas_click(self, event):
        idx = self._cov_hit_index(event.y)
        if idx >= 0:
            cid = self._cov_items[idx]["id"]
            self._set_spotlight(None if self._spotlight_class == cid else cid)

    def _on_cov_canvas_motion(self, event):
        idx = self._cov_hit_index(event.y)
        if idx != self._cov_hover_idx:
            self._cov_hover_idx = idx
            self._draw_cov_canvas()

    def _on_cov_canvas_leave(self, _event):
        if self._cov_hover_idx != -1:
            self._cov_hover_idx = -1
            self._draw_cov_canvas()

    def _on_cov_canvas_wheel(self, event):
        if not self._cov_items:
            return
        delta = -1 if event.delta > 0 else 1
        self._cov_scroll_offset = max(0, self._cov_scroll_offset + delta)
        self._draw_cov_canvas()

    # --- Lifecycle & Taskbar Restore Guard ---
    def on_show(self):
        if self.stage.winfo_width() > 160 and self.stage.winfo_height() > 120:
            cur = (self.stage.winfo_width(), self.stage.winfo_height())
            if abs(cur[0] - self._stage_size[0]) >= 16 or abs(cur[1] - self._stage_size[1]) >= 16:
                self._stage_size = cur
                self._scaled_cache.clear()
                self._split_pair_cache = (None, None, None, "", "")
                self._base_photo_cache = (None, None)
                self._refresh_canvases(fast=False)

    def on_hide(self):
        for attr in ("_resize_job", "_slider_job", "_ego_job", "_split_job"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)

    def handle_key(self, keysym: str):
        if keysym == "Left":
            self._step_val(-1)
        elif keysym == "Right":
            self._step_val(1)
        elif keysym in ("r", "R"):
            self._random_val()
        elif keysym == "space":
            self._run_inference()
        elif keysym == "Escape":
            if self._spotlight_class is not None:
                self._set_spotlight(None)

    def _on_stage_configure(self, event):
        # Critical Taskbar Minimize/Restore guard: NEVER rebuild canvases while minimized or if size didn't change!
        try:
            if self.winfo_toplevel().state() == "iconic" or not self.winfo_ismapped():
                return
        except Exception:
            pass
        w, h = int(event.width), int(event.height)
        if w < 180 or h < 140:
            return
        if abs(w - self._stage_size[0]) < 16 and abs(h - self._stage_size[1]) < 16:
            return
        self._stage_size = (w, h)
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.after(90, self._apply_stage_resize)

    def _apply_stage_resize(self):
        self._resize_job = None
        try:
            if self.winfo_toplevel().state() == "iconic":
                return
        except Exception:
            pass
        self._scaled_cache.clear()
        self._split_pair_cache = (None, None, None, "", "")
        self._base_photo_cache = (None, None)
        self._refresh_canvases(fast=False)

    def _on_view_mode_change(self, _val=None):
        self._refresh_canvases(fast=False)
        if self._on_scene_pulse is not None:
            self._on_scene_pulse("accent")

    # --- Spotlight Handling ---
    def _set_spotlight(self, cid: int | None):
        if self._spotlight_class == cid:
            return
        self._spotlight_class = cid
        self.legend.set_active(cid)
        if cid is not None:
            self.spotlight_pill.configure(text=f"✦ Đang soi riêng: {CLASSES[cid]} ({CLASSES_VI[CLASSES[cid]]}) · Esc tắt")
        else:
            self.spotlight_pill.configure(text="")
        self._split_pair_cache = (None, None, None, "", "")
        self._draw_cov_canvas()
        self._refresh_canvases(fast=True)

    # --- Data Loading & Instant Neighbor-Prefetched Navigation ---
    def _reset_metrics(self):
        self._cov_items = []
        self._cov_scroll_offset = 0
        self._kpi_values = ("—", "—", "—", "emerald")
        self._draw_kpi_canvas()
        self._draw_cov_canvas()
        self.metrics_lbl.configure(
            text="Đã nạp ảnh mới.\nNhấn ▶ Chạy suy luận (hoặc Space) để phân vùng & đối chiếu.",
            fg=resolve_color("muted", self._mode),
        )

    def _apply_val_filter(self, choice: str):
        if "night" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "night"]
        elif "rainy" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("weather") == "rainy"]
        elif "snowy" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("weather") == "snowy"]
        elif "other" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "other"]
        elif "day" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "day"]
        else:
            self.filtered_rows = list(self.val_rows)
        if self.filtered_rows:
            self._load_val_index(0, auto_run=bool(self.autorun_var.get()))

    def _step_val(self, delta: int):
        if not self.filtered_rows:
            return
        self._load_val_index((self.cur_idx + delta) % len(self.filtered_rows), auto_run=bool(self.autorun_var.get()))

    def _random_val(self):
        if not self.filtered_rows:
            return
        self._load_val_index(random.randrange(len(self.filtered_rows)), auto_run=bool(self.autorun_var.get()))

    def _load_val_index(self, idx: int, auto_run: bool = False, *, pulse: bool = True):
        self._req_id += 1
        self.cur_idx = idx
        row = self.filtered_rows[idx]
        img, rgb, gt = self._read_val_row_cached(row)
        tag = self.tags_map.get(row["id"], {})
        self.current_image = img
        self._current_rgb = rgb
        self.current_gt = gt
        prefix = "Demo Mẫu" if getattr(self, "_using_demo_bundle", False) else "BDD100K Val"
        self.current_label = (
            f"{prefix} [{idx + 1}/{len(self.filtered_rows)}]: {row['id']} "
            f"({tag.get('timeofday', '?')} / {tag.get('weather', '?')} / {tag.get('surface', '?')})"
        )
        self.res_primary = None
        self.res_compare = None
        self._invalidate_caches(clear_gt_eval=True)
        self._reset_metrics()
        self._refresh_canvases(fast=False)
        self._prefetch_neighbors(idx)
        if pulse and self._on_scene_pulse is not None:
            self._on_scene_pulse("accent")
        if auto_run:
            self._run_inference()

    def _open_local_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh giao thông để phân vùng",
            filetypes=[("Ảnh", "*.jpg;*.jpeg;*.png;*.bmp;*.webp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        self._req_id += 1
        self.current_image = open_image(Path(path))
        self._current_rgb = np.asarray(self.current_image, dtype=np.uint8)
        self.current_gt = None
        self.current_label = f"Ảnh ngoài: {Path(path).name} ({self.current_image.width}×{self.current_image.height})"
        self.res_primary = None
        self.res_compare = None
        self._invalidate_caches(clear_gt_eval=True)
        self._reset_metrics()
        self._refresh_canvases(fast=False)
        if self._on_scene_pulse is not None:
            self._on_scene_pulse("accent")
        if bool(self.autorun_var.get()):
            self._run_inference()

    # --- Background Inference + Background GT Evaluation ---
    def _run_inference(self):
        if self._busy or self.current_image is None:
            return
        p_key = self.key_by_label.get(self.primary_var.get())
        c_lbl = self.compare_var.get()
        c_key = self.key_by_label.get(c_lbl) if c_lbl in self.key_by_label else None
        tta = self.tta_var.get()
        if not p_key:
            return

        self._busy = True
        self.run_btn.configure(state="disabled", text="Đang xử lý…")
        self.load_bar.pack(fill="x", padx=10, pady=(0, 6))
        self.load_bar.start()

        first_load = not self.engine.is_cached(p_key)
        cmp_note = f" + {c_key}" if (c_key and c_key != p_key) else ""
        if first_load and p_key == "v8_ultra_5fam":
            msg = "Đang nạp 9 mô hình v8 Ultra vào GPU (lần đầu ~10s, các ảnh sau ~0,8s)…"
        elif first_load:
            msg = f"Đang nạp lần đầu {p_key}{cmp_note} vào GPU…"
        else:
            msg = f"Đang suy luận nhanh {p_key}{cmp_note} ({tta})…"
        self.status_cb(msg)
        self.visual_title.configure(text=f"{self.current_label}  —  [{msg}]")

        img_copy = self.current_image.copy()
        gt_ref = self.current_gt.copy() if self.current_gt is not None else None
        req_id = self._req_id

        def _worker():
            try:
                rp = self.engine.predict_image(img_copy, p_key, tta_mode=tta)
                rc = self.engine.predict_image(img_copy, c_key, tta_mode=tta) if (c_key and c_key != p_key) else None
                ev_p = evaluate_prediction_vs_gt(gt_ref, rp.mask) if gt_ref is not None else None
                ev_c = evaluate_prediction_vs_gt(gt_ref, rc.mask) if (gt_ref is not None and rc is not None) else None
                self.after(0, lambda p=rp, c=rc, ep=ev_p, ec=ev_c, rid=req_id: self._on_done(p, c, ep, ec, None, rid))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg, rid=req_id: self._on_done(None, None, None, None, e, rid))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, rp, rc, ev_p, ev_c, err, req_id: int = -1):
        self._busy = False
        self.load_bar.stop()
        self.load_bar.pack_forget()
        self.run_btn.configure(state="normal", text="▶ Chạy suy luận")
        if err:
            self.status_cb(f"Lỗi suy luận: {err}")
            messagebox.showerror("Lỗi suy luận", err)
            return
        if req_id != self._req_id:
            return
        self.res_primary = rp
        self.res_compare = rc
        self._invalidate_caches(clear_gt_eval=False)
        self._gt_eval_cache = (ev_p, ev_c)
        self.status_cb(
            f"Xong {rp.model_key} ({rp.tta_mode}) · {rp.latency_ms:.0f} ms ({rp.fps:.1f} FPS) · VRAM {rp.vram_gb:.2f} GB"
        )
        self._refresh_canvases(fast=False)
        self._refresh_metrics()
        if self._on_scene_pulse is not None:
            self._on_scene_pulse("emerald")

    # --- Debounced Slider & Ego Callbacks ---
    def _on_opacity_change(self, val):
        self.opacity_lbl.configure(text=f"{int(round(float(val) * 100))}%")
        self._split_pair_cache = (None, None, None, "", "")
        if self._slider_job is not None:
            try:
                self.after_cancel(self._slider_job)
            except Exception:
                pass
        self._slider_job = self.after(14, self._flush_opacity_update)

    def _flush_opacity_update(self):
        self._slider_job = None
        self._refresh_canvases(fast=True)

    def _on_ego_mode_change(self, _val=None):
        self._split_pair_cache = (None, None, None, "", "")
        self._refresh_canvases(fast=True)
        self._refresh_metrics()

    def _on_ego_pct_change(self, val):
        self.ego_pct_lbl.configure(text=f"{int(round(float(val)))}%")
        if self.ego_mode_var.get() != "Cắt đáy":
            self.ego_mode_var.set("Cắt đáy")
        self._split_pair_cache = (None, None, None, "", "")
        if self._ego_job is not None:
            try:
                self.after_cancel(self._ego_job)
            except Exception:
                pass
        self._ego_job = self.after(28, self._flush_ego_update)

    def _flush_ego_update(self):
        self._ego_job = None
        self._refresh_canvases(fast=True)
        self._refresh_metrics()

    # --- Interactive Split Curtain Handlers (< 4 ms / 250 FPS!) ---
    def _on_split_slider(self, val):
        self._split_ratio = float(val)
        self._schedule_split_redraw()

    def _on_split_drag(self, event):
        lbl_w = max(1, self.split_img_lbl.winfo_width())
        img_w = max(1, self._split_canvas_w)
        x_offset = max(0, (lbl_w - img_w) // 2)
        ratio = (event.x - x_offset) / img_w
        self._split_ratio = float(np.clip(ratio, 0.02, 0.98))
        self.split_var.set(self._split_ratio)
        self._schedule_split_redraw()

    def _schedule_split_redraw(self):
        if self._split_job is not None:
            return
        self._split_job = self.after(10, self._redraw_split_fast)

    def _redraw_split_fast(self):
        self._split_job = None
        _, left_rgb, right_rgb, l_lbl, r_lbl = self._split_pair_cache
        if left_rgb is None or right_rgb is None:
            self._refresh_canvases(fast=True)
            return
        comp = render_split_comparison(left_rgb, right_rgb, self._split_ratio, left_label=l_lbl, right_label=r_lbl)
        photo = ImageTk.PhotoImage(comp)
        self._split_img_ref = photo
        self._split_canvas_w = comp.width
        self.split_img_lbl.configure(text="", image=photo)

    # --- 3-Level Cached Ego + Display-Scale Data Helpers ---
    def _get_ego_filtered(self) -> tuple[np.ndarray | None, float, np.ndarray | None, tuple[str, float]]:
        mode_key = EGO_MODE_MAP.get(self.ego_mode_var.get(), "auto")
        pct = round(float(self.ego_pct_var.get()), 1) if mode_key == "manual" else 0.0
        ego_key = (mode_key, pct)
        if ego_key in self._ego_cache:
            dp, hp, dc = self._ego_cache[ego_key]
            return dp, hp, dc, ego_key

        if self._current_rgb is None:
            return None, 0.0, None, ego_key
        if self.res_primary is not None:
            dp, hp = apply_ego_hood_filter(
                self.res_primary.mask, self._current_rgb, mode=mode_key, manual_bottom_pct=float(self.ego_pct_var.get())
            )
        else:
            dp, hp = None, 0.0
        if self.res_compare is not None:
            dc, _ = apply_ego_hood_filter(
                self.res_compare.mask, self._current_rgb, mode=mode_key, manual_bottom_pct=float(self.ego_pct_var.get())
            )
        else:
            dc = None
        self._ego_cache[ego_key] = (dp, hp, dc)
        return dp, hp, dc, ego_key

    def _get_scaled_arrays(self, max_w: int, max_h: int) -> dict | None:
        if self._current_rgb is None:
            return None
        ih, iw = self._current_rgb.shape[:2]
        scale = min(max(32, max_w) / max(1, iw), max(32, max_h) / max(1, ih))
        nw = max(32, int(round(iw * scale)))
        nh = max(32, int(round(ih * scale)))
        dp, hp, dc, ego_key = self._get_ego_filtered()
        skey = (nw, nh, ego_key)
        cached = self._scaled_cache.get(skey)
        if cached is not None:
            return cached

        def _rz_img(arr: np.ndarray) -> np.ndarray:
            if arr.shape[1] == nw and arr.shape[0] == nh:
                return arr
            interp = cv2.INTER_AREA if nw < arr.shape[1] else cv2.INTER_LINEAR
            return cv2.resize(arr, (nw, nh), interpolation=interp)

        def _rz_mask(m: np.ndarray | None) -> np.ndarray | None:
            if m is None:
                return None
            if m.shape[1] == nw and m.shape[0] == nh:
                return m
            return cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)

        bundle = {
            "w": nw,
            "h": nh,
            "hid_p": hp,
            "rgb": _rz_img(self._current_rgb),
            "gt": _rz_mask(self.current_gt),
            "dp": _rz_mask(dp),
            "rp": _rz_mask(self.res_primary.mask if self.res_primary is not None else None),
            "dc": _rz_mask(dc),
            "rc": _rz_mask(self.res_compare.mask if self.res_compare is not None else None),
        }
        if len(self._scaled_cache) >= 4:
            self._scaled_cache.clear()
        self._scaled_cache[skey] = bundle
        return bundle

    def _update_ego_banner(self, hid_p: float):
        self._last_ego_hidden_pct = hid_p
        ego_label = self.ego_mode_var.get()
        muted = resolve_color("muted", self._mode)
        emerald = resolve_color("emerald", self._mode)
        if self.res_primary is None:
            self.ego_info_lbl.configure(
                text="Tự động nhận diện & ẩn vùng mũi xe/táp-lô (mIoU GT luôn tính trên mask gốc)",
                fg=muted,
            )
        elif ego_label == "Tắt":
            self.ego_info_lbl.configure(text="Bộ lọc mũi xe đang Tắt (hiển thị toàn bộ dự đoán 19 lớp)", fg=muted)
        elif hid_p > 0.0:
            self.ego_info_lbl.configure(
                text=f"✓ Đã ẩn {hid_p:.1f}% vùng mũi xe ({ego_label}) · mIoU GT vẫn tính trên mask gốc",
                fg=emerald,
            )
        else:
            self.ego_info_lbl.configure(
                text="✓ Không phát hiện mũi xe trong khung hình này (0,0% ẩn · giữ nguyên 100% mặt đường)",
                fg=muted,
            )

    def _compute_panel_count(self, mode: str) -> int:
        if mode == "Khác biệt A→B" and self.res_primary is not None and self.res_compare is not None:
            return 4
        n = 1
        if self.current_gt is not None:
            n += 1
        if self.res_compare is not None:
            n += 1
        if self.res_primary is not None:
            n += 1
        return min(4, n)

    def _refresh_canvases(self, *, fast: bool = False):
        if self.current_image is None:
            return
        mode = self.view_var.get()
        op = float(self.opacity_var.get())
        spot = self._spotlight_class

        hint = ""
        if self.res_primary is None and mode != "Kéo rèm A|B":
            hint = "  —  [Nhấn ▶ Chạy suy luận hoặc Space]"
        elif mode == "Khác biệt A→B" and self.res_compare is None:
            hint = "  —  [Chọn thêm mô hình Đối chiếu rồi nhấn ▶ Chạy suy luận]"
        elif mode == "Lỗi GT" and self.current_gt is None:
            hint = "  —  [Ảnh ngoài không có GT BDD100K — đang hiển thị Overlay]"
        self.visual_title.configure(text=(self.current_label or "Chưa chọn ảnh") + hint)

        stage_w = max(480, self._stage_size[0])
        stage_h = max(280, self._stage_size[1])

        # --- Interactive A|B Curtain Wipe Mode ---
        if mode == "Kéo rèm A|B":
            if self._active_stage_mode != "split":
                self.grid_frame.grid_remove()
                self.split_frame.grid(row=0, column=0, sticky="nsew")
                self._active_stage_mode = "split"

            max_w = max(320, stage_w - 28)
            max_h = max(200, stage_h - 82)
            bundle = self._get_scaled_arrays(max_w, max_h)
            if bundle is None:
                return
            self._update_ego_banner(bundle["hid_p"])

            rgb_s = bundle["rgb"]
            dp_s, dc_s, gt_s = bundle["dp"], bundle["dc"], bundle["gt"]

            if dp_s is not None and dc_s is not None:
                left_label = f"A: {self.res_compare.model_key}"
                right_label = f"B: {self.res_primary.model_key}"
                left_rgb = render_overlay_np(rgb_s, dc_s, op, spotlight_class=spot)
                right_rgb = render_overlay_np(rgb_s, dp_s, op, spotlight_class=spot)
            elif dp_s is not None:
                left_label = "A: Ảnh gốc"
                right_label = f"B: {self.res_primary.model_key}"
                left_rgb = rgb_s
                right_rgb = render_overlay_np(rgb_s, dp_s, op, spotlight_class=spot)
            elif gt_s is not None:
                left_label = "A: Ảnh gốc"
                right_label = "B: Nhãn thật BDD100K (GT)"
                left_rgb = rgb_s
                right_rgb = render_overlay_np(rgb_s, gt_s, op, spotlight_class=spot)
            else:
                left_label, right_label = "A: Ảnh gốc", "B: Chưa chạy mô hình"
                left_rgb = right_rgb = rgb_s

            self.split_left_lbl.configure(text=f"◀ {left_label}")
            self.split_right_lbl.configure(text=f"{right_label} ▶")
            self.split_header.configure(
                text=f"Kéo rèm trực tiếp trên ảnh để so sánh  {left_label}  |  {right_label}  (Độ phủ {int(round(op * 100))}%)"
            )
            self._split_pair_cache = (
                (bundle["w"], bundle["h"], round(op, 2), spot),
                left_rgb,
                right_rgb,
                left_label,
                right_label,
            )
            comp = render_split_comparison(left_rgb, right_rgb, self._split_ratio, left_label=left_label, right_label=right_label)
            photo = ImageTk.PhotoImage(comp)
            self._split_img_ref = photo
            self._split_canvas_w = comp.width
            self.split_img_lbl.configure(text="", image=photo)
            return

        # --- Persistent Responsive 2x2 Native Grid Mode ---
        if self._active_stage_mode != "grid":
            self.split_frame.grid_remove()
            self.grid_frame.grid(row=0, column=0, sticky="nsew")
            self._active_stage_mode = "grid"

        n_panels = self._compute_panel_count(mode)
        cols = 2 if n_panels > 1 else 1
        rows = 2 if n_panels > 2 else 1
        tile_w = max(240, (stage_w - (24 if cols == 2 else 12)) // cols - 12)
        tile_h = max(140, (stage_h - (24 if rows == 2 else 12)) // rows - 32)

        bundle = self._get_scaled_arrays(tile_w, tile_h)
        if bundle is None:
            return
        self._update_ego_banner(bundle["hid_p"])

        rgb_s = bundle["rgb"]
        gt_s = bundle["gt"]
        dp_s, rp_s = bundle["dp"], bundle["rp"]
        dc_s, rc_s = bundle["dc"], bundle["rc"]

        # Cache Panel 0 PhotoImage so dragging the Opacity slider skips re-uploading the unchanged original image!
        bkey = (id(rgb_s), bundle["w"], bundle["h"])
        if self._base_photo_cache[0] == bkey and self._base_photo_cache[1] is not None:
            base_photo = self._base_photo_cache[1]
        else:
            base_photo = ImageTk.PhotoImage(Image.fromarray(rgb_s))
            self._base_photo_cache = (bkey, base_photo)

        panels: list[tuple[str, Image.Image | ImageTk.PhotoImage]] = []
        if mode == "Khác biệt A→B" and dp_s is not None and dc_s is not None:
            panels = [
                ("Ảnh gốc", base_photo),
                (f"Đối chiếu (A): {self.res_compare.model_key}", render_overlay(rgb_s, dc_s, op, spotlight_class=spot)),
                (f"Chính (B): {self.res_primary.model_key}", render_overlay(rgb_s, dp_s, op, spotlight_class=spot)),
                ("Vùng thay đổi (A → B)", render_diff_map(rgb_s, dc_s, dp_s, spotlight_class=spot)),
            ]
        else:
            panels.append(("Ảnh gốc", base_photo))
            if gt_s is not None:
                gt_img = (
                    render_color_mask(gt_s, spotlight_class=spot)
                    if mode == "Mask màu"
                    else render_overlay(rgb_s, gt_s, op, spotlight_class=spot)
                )
                panels.append(("Nhãn thật BDD100K (GT)", gt_img))

            def _mk(raw_m, filt_m, prefix):
                if mode == "Mask màu":
                    return (prefix, render_color_mask(filt_m, spotlight_class=spot))
                if mode == "Lỗi GT" and gt_s is not None:
                    return (f"Lỗi GT (Đỏ=Sai, Xanh=Đúng) · {prefix}", render_error_map(rgb_s, gt_s, raw_m, spotlight_class=spot))
                return (prefix, render_overlay(rgb_s, filt_m, op, spotlight_class=spot))

            if dc_s is not None and rc_s is not None:
                panels.append(_mk(rc_s, dc_s, f"Đối chiếu: {self.res_compare.model_key}"))
            if dp_s is not None and rp_s is not None:
                panels.append(_mk(rp_s, dp_s, f"Chính: {self.res_primary.model_key}"))

        for c in range(2):
            self.grid_frame.grid_columnconfigure(c, weight=(1 if c < cols else 0))
        for r in range(2):
            self.grid_frame.grid_rowconfigure(r, weight=(1 if r < rows else 0))

        for idx in range(4):
            cell, t_lbl, i_lbl = self._slots[idx]
            if idx < len(panels):
                title, obj = panels[idx]
                r, c = divmod(idx, cols)
                cell.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
                if t_lbl.cget("text") != title:
                    t_lbl.configure(text=title)
                if isinstance(obj, ImageTk.PhotoImage):
                    photo = obj
                else:
                    photo, _, _ = fit_photo_image(obj, tile_w, tile_h, fast=fast)
                if self._slot_img_refs[idx] is not photo:
                    self._slot_img_refs[idx] = photo
                    i_lbl.configure(image=photo)
            else:
                cell.grid_remove()
                self._slot_img_refs[idx] = None

    # --- Metrics & Single-Canvas Class Bars ---
    def _refresh_metrics(self):
        if self.res_primary is None:
            return
        rp = self.res_primary
        dp, hid_p, dc, _ = self._get_ego_filtered()
        disp_p = dp if dp is not None else rp.mask
        ev_p, ev_c = self._gt_eval_cache

        if ev_p is not None:
            v0 = fmt_pct_ui(ev_p["miou"])
            if ev_c is not None:
                v1 = fmt_pct_ui(ev_c["miou"])
                diff_pp = 100.0 * ((ev_p["miou"] or 0.0) - (ev_c["miou"] or 0.0))
                v2 = f"{diff_pp:+.2f}"
                dcol = "emerald" if diff_pp >= 0 else "danger"
            else:
                v1, v2, dcol = "—", "—", "muted"
        else:
            v0, v1 = "No GT", "—"
            if dc is not None:
                v2, dcol = f"{100.0 * float((disp_p != dc).mean()):.1f}%", "amber"
            else:
                v2, dcol = "—", "muted"

        self._kpi_values = (v0, v1, v2, dcol)
        self._draw_kpi_canvas()

        ego_label = self.ego_mode_var.get()
        ego_line = f"Ẩn mũi xe ({ego_label}): {hid_p:.1f}%" if ego_label != "Tắt" else "Ẩn mũi xe: Tắt"
        lines = [
            f"Chính: {rp.model_key} ({rp.tta_mode} · {rp.input_size[0]}×{rp.input_size[1]})",
            f"Tốc độ: {rp.latency_ms:.0f} ms ({rp.fps:.2f} FPS) · VRAM {rp.vram_gb:.2f} GB",
            ego_line,
        ]
        if ev_p is not None:
            lines.append(f"Pixel Acc: {fmt_pct_ui(ev_p['pixel_accuracy'])} · BF1: {fmt_pct_ui(ev_p['boundary_f1'])}")
            if self.res_compare is not None and ev_c is not None:
                lines.append(f"Đối chiếu: {self.res_compare.model_key} ({fmt_pct_ui(ev_c['miou'])})")
        elif self.res_compare is not None and dc is not None:
            chg_pct = 100.0 * float((disp_p != dc).mean())
            lines.append(f"Khác biệt vs {self.res_compare.model_key}: {chg_pct:.2f}% px")

        self.metrics_lbl.configure(text="\n".join(lines), fg=resolve_color("text", self._mode))

        cov = mask_class_coverage(disp_p) if hid_p > 0.0 else rp.coverage
        per_cls_iou = (ev_p or {}).get("per_class_iou") or {}
        items = []
        for item in cov:
            iou_v = per_cls_iou.get(item["name"])
            stat_txt = f"{item['pct']:4.1f}% · IoU {100.0 * iou_v:.0f}%" if iou_v is not None else f"{item['pct']:5.1f}%"
            items.append({
                "id": item["id"],
                "hex": rgb_to_hex(item["color"]),
                "label": f"{item['name']} ({item['name_vi']})",
                "stat": stat_txt,
                "pct": item["pct"],
            })
        self._cov_items = items
        self._cov_scroll_offset = 0
        self._draw_cov_canvas()

    # --- Full-Resolution PNG Export ---
    def _build_fullres_panels(self) -> list[tuple[str, Image.Image]]:
        if self.current_image is None:
            return []
        op = float(self.opacity_var.get())
        mode = self.view_var.get()
        spot = self._spotlight_class
        dp, _, dc, _ = self._get_ego_filtered()

        if mode == "Kéo rèm A|B":
            rgb_full = self._current_rgb
            if dp is not None and dc is not None:
                l_lbl, r_lbl = f"A: {self.res_compare.model_key}", f"B: {self.res_primary.model_key}"
                l_rgb = render_overlay_np(rgb_full, dc, op, spotlight_class=spot)
                r_rgb = render_overlay_np(rgb_full, dp, op, spotlight_class=spot)
            elif dp is not None:
                l_lbl, r_lbl = "A: Ảnh gốc", f"B: {self.res_primary.model_key}"
                l_rgb, r_rgb = rgb_full, render_overlay_np(rgb_full, dp, op, spotlight_class=spot)
            elif self.current_gt is not None:
                l_lbl, r_lbl = "A: Ảnh gốc", "B: Nhãn thật BDD100K (GT)"
                l_rgb, r_rgb = rgb_full, render_overlay_np(rgb_full, self.current_gt, op, spotlight_class=spot)
            else:
                return [("Ảnh gốc", self.current_image)]
            comp = render_split_comparison(l_rgb, r_rgb, self._split_ratio, left_label=l_lbl, right_label=r_lbl)
            return [(f"Kéo rèm A|B · {l_lbl} vs {r_lbl}", comp)]

        if mode == "Khác biệt A→B" and dp is not None and dc is not None:
            return [
                ("Ảnh gốc", self.current_image),
                (f"Đối chiếu (A): {self.res_compare.model_key}", render_overlay(self.current_image, dc, op, spotlight_class=spot)),
                (f"Chính (B): {self.res_primary.model_key}", render_overlay(self.current_image, dp, op, spotlight_class=spot)),
                ("Vùng thay đổi (A → B)", render_diff_map(self.current_image, dc, dp, spotlight_class=spot)),
            ]

        panels = [("Ảnh gốc", self.current_image)]
        if self.current_gt is not None:
            gt_img = (
                render_color_mask(self.current_gt, spotlight_class=spot)
                if mode == "Mask màu"
                else render_overlay(self.current_image, self.current_gt, op, spotlight_class=spot)
            )
            panels.append(("Nhãn thật BDD100K (GT)", gt_img))

        def _render_res(raw_mask, filtered_mask, title_prefix):
            if mode == "Mask màu":
                return (title_prefix, render_color_mask(filtered_mask, spotlight_class=spot))
            if mode == "Lỗi GT" and self.current_gt is not None:
                return (f"Lỗi GT (Đỏ=Sai, Xanh=Đúng) · {title_prefix}", render_error_map(self.current_image, self.current_gt, raw_mask, spotlight_class=spot))
            return (title_prefix, render_overlay(self.current_image, filtered_mask, op, spotlight_class=spot))

        if dc is not None:
            panels.append(_render_res(self.res_compare.mask, dc, f"Đối chiếu: {self.res_compare.model_key}"))
        if dp is not None:
            panels.append(_render_res(self.res_primary.mask, dp, f"Chính: {self.res_primary.model_key}"))
        return panels

    def _export_panel(self):
        panels = self._build_fullres_panels()
        if not panels:
            return
        out = filedialog.asksaveasfilename(
            title="Lưu ảnh đối chiếu PNG",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="m33_v8_ultra_comparison.png",
        )
        if not out:
            return
        tile_w = 1080 if len(panels) == 1 else 540
        strip = compose_comparison_panel(panels, footer_text=self.current_label, tile_width=tile_w)
        strip.save(out)
        self.status_cb(f"Đã lưu ảnh đối chiếu tại: {out}")
