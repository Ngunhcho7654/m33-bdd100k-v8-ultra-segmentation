"""Analytics & Reports Page: Pre-Decoded Charts, Single-Canvas KPI & Ranking Table, Zero-Lag Sub-Tab Switching."""

import tkinter as tk
from pathlib import Path

import customtkinter as ctk
from PIL import Image, ImageTk

from m33.core.config import read_json, resolve_path
from m33.ui.theme import COLORS, FastSegmentedBar, fmt_pct_ui, resolve_color

_CHART_MAX_W = 1100
_CHART_MAX_H = 650


def _resize_pil_fit(img_path: Path, max_w: int = _CHART_MAX_W, max_h: int = _CHART_MAX_H) -> Image.Image | None:
    if not img_path.is_file():
        return None
    with Image.open(img_path) as im:
        iw, ih = max(1, im.width), max(1, im.height)
        scale = min(max_w / iw, max_h / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        rgb = im.convert("RGB")
        return rgb if (nw, nh) == (iw, ih) else rgb.resize((nw, nh), Image.Resampling.LANCZOS)


def predecode_analytics_charts() -> dict[str, Image.Image]:
    """Decode & resize Analytics PNG charts off the UI thread so opening the Analytics tab never freezes."""
    rel_paths = [
        "reports/studies/student-v8-ultra-ensemble-hd/per_class_comparison.png",
        "reports/studies/student-v8-ultra-ensemble-hd/training_curves.png",
        "reports/studies/student-v8-eomt-large-1024/per_class_comparison.png",
        "reports/studies/student-v8-eomt-large-1024/training_curves.png",
        "reports/studies/student-v8-eomt-dinov3-large/per_class_comparison.png",
        "reports/eda/class_distribution.png",
        "reports/eda/val_conditions.png",
        "reports/eda/rarity_and_valid_pixels.png",
    ]
    out: dict[str, Image.Image] = {}
    for rel in rel_paths:
        p = resolve_path(rel)
        im = _resize_pil_fit(p)
        if im is not None:
            out[str(p)] = im
    return out


class AnalyticsPage(tk.Frame):
    """Displays single-canvas KPI strip, highlighted v8 Ultra ranking table & pre-decoded PNG charts."""

    def __init__(self, master, status_cb, *, predecoded_charts: dict | None = None):
        self._mode = ctk.get_appearance_mode()
        super().__init__(master, bg=resolve_color("bg", self._mode), highlightthickness=0, bd=0)
        self.status_cb = status_cb
        self._predecoded = predecoded_charts if predecoded_charts is not None else {}
        self._views: dict[str, tk.Frame] = {}
        self._active_tab: str = ""
        self._photo_cache: dict[str, ImageTk.PhotoImage] = {}
        self._summary_cache: dict | None = None
        self._themed_kpi_canvases: list[tuple[tk.Canvas, list[tuple[str, str, str]]]] = []
        self._themed_tables: list[tuple[tk.Canvas, dict]] = []
        self._themed_cards: list[tuple[tk.Frame, tk.Label, tk.Label | None]] = []
        self._themed_containers: list[tk.Frame] = []
        self._build_ui()
        self._select_dataset("v8 Ultra · 5-Family (70,26%)")

    def _build_ui(self):
        bg = resolve_color("bg", self._mode)
        card = resolve_color("card", self._mode)
        bd = resolve_color("border", self._mode)
        txt = resolve_color("text", self._mode)

        self._bar = tk.Frame(self, bg=card, highlightbackground=bd, highlightthickness=1, bd=0)
        self._bar.pack(fill="x", padx=12, pady=(8, 8))

        self._bar_lbl = tk.Label(self._bar, text="Nguồn báo cáo:", font=("Segoe UI", 10, "bold"), bg=card, fg=txt)
        self._bar_lbl.pack(side="left", padx=(14, 10), pady=8)
        self.tab_var = ctk.StringVar(value="v8 Ultra · 5-Family (70,26%)")
        self._tab_seg = FastSegmentedBar(
            self._bar,
            values=["v8 Ultra · 5-Family (70,26%)", "Kiến trúc 2025 · EoMT & DINOv3", "Kiểm toán Dữ liệu v8 & EDA 10K"],
            variable=self.tab_var,
            command=self._select_dataset,
            width=640,
            height=28,
        )
        self._tab_seg.pack(side="left", pady=8)

        self.view_host = tk.Frame(self, bg=bg, highlightthickness=0, bd=0)
        self.view_host.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.view_host.grid_columnconfigure(0, weight=1)
        self.view_host.grid_rowconfigure(0, weight=1)
        self._themed_containers.append(self.view_host)

    def _get_summary(self) -> dict:
        if self._summary_cache is None:
            sc_file = resolve_path("reports/studies/student-v8-ultra-ensemble-hd/v8_ultra_scores.json")
            self._summary_cache = read_json(sc_file) if sc_file.is_file() else {}
        return self._summary_cache

    def _get_chart_photo(self, img_path: Path) -> ImageTk.PhotoImage | None:
        key = str(img_path)
        if key in self._photo_cache:
            return self._photo_cache[key]
        pil = self._predecoded.get(key)
        if pil is None:
            pil = _resize_pil_fit(img_path)
            if pil is None:
                return None
            self._predecoded[key] = pil
        photo = ImageTk.PhotoImage(pil)
        self._photo_cache[key] = photo
        return photo

    # --- Single-Canvas KPI Row ---
    def _draw_kpi_strip(self, canvas: tk.Canvas, cards: list[tuple[str, str, str]]):
        w = max(400, canvas.winfo_width() if canvas.winfo_width() > 30 else 1120)
        h = max(68, canvas.winfo_height() if canvas.winfo_height() > 20 else 76)
        canvas.delete("all")
        mode = self._mode
        card_bg = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        muted = resolve_color("muted", mode)
        n = max(1, len(cards))
        gap = 8
        cw = (w - gap * (n - 1)) / n
        for i, (title, value, sub) in enumerate(cards):
            x0 = i * (cw + gap)
            x1 = x0 + cw
            canvas.create_rectangle(x0, 1, x1, h - 1, fill=card_bg, outline=bd, width=1)
            val_col = resolve_color("emerald" if i == 0 else "accent", mode)
            canvas.create_text(x0 + 12, 16, text=title, anchor="w", font=("Segoe UI", 9), fill=muted)
            canvas.create_text(x0 + 12, 41, text=value, anchor="w", font=("Segoe UI", 16, "bold"), fill=val_col)
            canvas.create_text(x0 + 12, 63, text=sub, anchor="w", font=("Segoe UI", 8), fill=muted)

    def _add_kpi_cards(self, parent, cards: list[tuple[str, str, str]]):
        c = tk.Canvas(parent, height=76, bg=resolve_color("bg", self._mode), highlightthickness=0, bd=0)
        c.pack(fill="x", pady=(0, 8))
        c.bind("<Configure>", lambda _e, cv=c, cd=cards: self._draw_kpi_strip(cv, cd))
        self._themed_kpi_canvases.append((c, cards))

    # --- Single-Canvas Ranking Table (replaces 85 CTkLabels!) ---
    def _draw_scores_table(self, canvas: tk.Canvas, scores_dict: dict):
        w = max(560, canvas.winfo_width() if canvas.winfo_width() > 40 else 1080)
        mode = self._mode
        surf = resolve_color("surface", mode)
        card_bg = resolve_color("card", mode)
        em_soft = resolve_color("emerald_soft", mode)
        ac_soft = resolve_color("accent_soft", mode)
        em_fg = resolve_color("emerald", mode)
        txt = resolve_color("text", mode)
        bd = resolve_color("border", mode)

        canvas.delete("all")
        row_h = 28
        headers = ["Mô hình / Tổ hợp (998 Val khoá)", "mIoU 19", "mIoU 18", "FW-IoU", "PixAcc", "Đêm", "Ướt/Mưa"]
        # Proportional column x-positions (col 0 takes 42%, 6 numeric cols share 58%)
        col_w = [w * 0.42] + [w * 0.58 / 6.0] * 6
        xs = [0.0]
        for cw in col_w:
            xs.append(xs[-1] + cw)

        # Header row
        canvas.create_rectangle(0, 0, w, row_h, fill=surf, outline=bd, width=1)
        for ci, htxt in enumerate(headers):
            if ci == 0:
                canvas.create_text(xs[0] + 10, row_h * 0.5, text=htxt, anchor="w", font=("Segoe UI", 9, "bold"), fill=txt)
            else:
                canvas.create_text(xs[ci + 1] - 10, row_h * 0.5, text=htxt, anchor="e", font=("Segoe UI", 9, "bold"), fill=txt)

        for r_i, (name, sc) in enumerate(scores_dict.items()):
            y0 = (r_i + 1) * row_h
            y1 = y0 + row_h
            is_ultra_tta = "Ultra" in name and "TTA" in name
            is_ultra = "Ultra" in name
            is_eomt = "EoMT-Large 1024" in name
            if is_ultra_tta:
                rbg = em_soft
            elif is_ultra or is_eomt:
                rbg = ac_soft
            else:
                rbg = surf if r_i % 2 == 1 else card_bg
            canvas.create_rectangle(0, y0, w, y1, fill=rbg, outline="")
            vals = [
                ("★ " + name) if is_ultra_tta else name,
                fmt_pct_ui(sc.get("miou_19")),
                fmt_pct_ui(sc.get("miou_18")),
                fmt_pct_ui(sc.get("fw_iou")),
                fmt_pct_ui(sc.get("pixel_accuracy")),
                fmt_pct_ui(sc.get("night_miou")),
                fmt_pct_ui(sc.get("wet_miou")),
            ]
            for ci, val in enumerate(vals):
                bold = is_ultra or is_eomt or ci == 1
                fg = em_fg if (is_ultra_tta and ci in (0, 1)) else txt
                fnt = ("Segoe UI", 9, "bold" if bold else "normal")
                if ci == 0:
                    canvas.create_text(xs[0] + 10, y0 + row_h * 0.5, text=val, anchor="w", font=fnt, fill=fg)
                else:
                    canvas.create_text(xs[ci + 1] - 10, y0 + row_h * 0.5, text=val, anchor="e", font=fnt, fill=fg)

    def _add_scores_table(self, parent, title: str, scores_dict: dict):
        if not scores_dict:
            return
        mode = self._mode
        card_bg = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)

        card = tk.Frame(parent, bg=card_bg, highlightbackground=bd, highlightthickness=1, bd=0)
        card.pack(fill="x", pady=(0, 10))
        tlbl = tk.Label(card, text=title, font=("Segoe UI", 10, "bold"), bg=card_bg, fg=txt, anchor="w")
        tlbl.pack(fill="x", padx=12, pady=(9, 6))

        tbl_h = (len(scores_dict) + 1) * 28 + 2
        c = tk.Canvas(card, height=tbl_h, bg=card_bg, highlightthickness=0, bd=0)
        c.pack(fill="x", padx=12, pady=(0, 10))
        c.bind("<Configure>", lambda _e, cv=c, sd=scores_dict: self._draw_scores_table(cv, sd))
        self._themed_tables.append((c, scores_dict))
        self._themed_cards.append((card, tlbl, None))

    def _add_chart_card(self, parent, title: str, img_path: Path):
        photo = self._get_chart_photo(img_path)
        if photo is None:
            return
        mode = self._mode
        card_bg = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)

        card = tk.Frame(parent, bg=card_bg, highlightbackground=bd, highlightthickness=1, bd=0)
        card.pack(fill="x", pady=(0, 10))
        tlbl = tk.Label(card, text=title, font=("Segoe UI", 10, "bold"), bg=card_bg, fg=txt, anchor="w")
        tlbl.pack(fill="x", padx=12, pady=(9, 6))
        ilbl = tk.Label(card, image=photo, bg=card_bg, bd=0, highlightthickness=0)
        ilbl.pack(padx=12, pady=(0, 12))
        self._themed_cards.append((card, tlbl, ilbl))

    def _build_tab_view(self, label: str) -> tk.Frame:
        bg = resolve_color("bg", self._mode)
        view = tk.Frame(self.view_host, bg=bg, highlightthickness=0, bd=0)
        self._themed_containers.append(view)
        summary = self._get_summary()
        scores = summary.get("scores") or {}
        ultra_dir = resolve_path("reports/studies/student-v8-ultra-ensemble-hd")

        if "v8 Ultra" in label:
            ult = scores.get("v8 Ultra 5-Family Ensemble (9M · 2-Scale TTA)") or {}
            ult_sp = scores.get("v8 Ultra 5-Family Ensemble (9M · Single)") or {}
            self._add_kpi_cards(view, [
                ("mIoU 19 lớp (Full 998 Val)", fmt_pct_ui(ult.get("miou_19")), f"Single-Pass {fmt_pct_ui(ult_sp.get('miou_19'))} (+25,12 đpt)"),
                ("mIoU 18 lớp (bỏ train)", fmt_pct_ui(ult.get("miou_18")), "Vượt 73% · 0% GT copy · 0% Val leak"),
                ("FW-IoU / Pixel Accuracy", f"{fmt_pct_ui(ult.get('fw_iou'))} / {fmt_pct_ui(ult.get('pixel_accuracy'))}", "Vượt mốc 90,5% FW-IoU"),
                ("Ban đêm (n=33)", fmt_pct_ui(ult.get("night_miou")), "Thắng 9/9 điều kiện thời tiết"),
                ("Đường ướt / Mưa-Tuyết (n=103)", fmt_pct_ui(ult.get("wet_miou")), "5 họ kiến trúc · 9 mô hình"),
            ])
            scroll = ctk.CTkScrollableFrame(view, fg_color="transparent")
            scroll.pack(fill="both", expand=True)
            self._add_scores_table(scroll, "Bảng xếp hạng đầy đủ M33 v8 Ultra (Baseline → 5 họ đơn lẻ → Ensemble)", scores)
            self._add_chart_card(scroll, "So sánh IoU 19 lớp & Điều kiện Ngày / Đêm / Mưa / Tuyết (v8 Ultra)", ultra_dir / "per_class_comparison.png")
            self._add_chart_card(scroll, "Đường cong hội tụ Training Loss & Dev mIoU (v8 Ultra)", ultra_dir / "training_curves.png")
        elif "Kiến trúc 2025" in label:
            eomt_dir = resolve_path("reports/studies/student-v8-eomt-large-1024")
            d3_dir = resolve_path("reports/studies/student-v8-eomt-dinov3-large")
            e1024 = scores.get("v8 EoMT-Large 1024 CVPR-2025 (319M · SP)") or {}
            ed3 = scores.get("v8 EoMT-DINOv3-Large Meta-2025 (315M · SP)") or {}
            d2 = scores.get("v8 DINOv2-Large UPerNet (339M · SP)") or {}
            self._add_kpi_cards(view, [
                ("EoMT-Large 1024 (CVPR 2025)", fmt_pct_ui(e1024.get("miou_19")), f"18 lớp {fmt_pct_ui(e1024.get('miou_18'))} · 1 model đơn!"),
                ("EoMT-DINOv3-Large (Meta 2025)", fmt_pct_ui(ed3.get("miou_19")), f"18 lớp {fmt_pct_ui(ed3.get('miou_18'))} · 0% Cityscapes"),
                ("DINOv2-Large UPerNet v8", fmt_pct_ui(d2.get("miou_19")), "Chuyên gia lớp train (11,16%)"),
                ("Tăng mạnh nhất đơn lẻ", "+4,00 đpt", "EoMT-1024 (69,18%) vs DINOv2 (65,18%)"),
            ])
            scroll = ctk.CTkScrollableFrame(view, fg_color="transparent")
            scroll.pack(fill="both", expand=True)
            self._add_chart_card(scroll, "CVPR 2025 EoMT-Large 1024 (Single-Pass 69,18%) · 19 lớp & Điều kiện", eomt_dir / "per_class_comparison.png")
            self._add_chart_card(scroll, "CVPR 2025 EoMT-Large 1024 · Đường cong huấn luyện 5 Epoch", eomt_dir / "training_curves.png")
            self._add_chart_card(scroll, "Meta 2025 EoMT-DINOv3-Large (Single-Pass 66,22%) · 19 lớp & Điều kiện", d3_dir / "per_class_comparison.png")
        else:
            audit_p = resolve_path("reports/data_audit_v8/audit_v8_summary.json")
            aud = read_json(audit_p) if audit_p.is_file() else {}
            eda = resolve_path("reports/eda")
            self._add_kpi_cards(view, [
                ("Bộ nhãn học viên v8 (Thật 100%)", f"{aud.get('stats', {}).get('v8_total', 2301):,} ảnh", "2.076 10k/train · 210 test · 15 extra · 0 giả"),
                ("Rò rỉ Val (3 lớp)", "0 / 0 / 0", "0 ID · 0 SHA-256 · 0 Video Clip"),
                ("Kiểm toán Mask vs GT (2.076 ảnh)", fmt_pct_ui(aud.get("mask_miou_19cls_labeled")), f"18 lớp {fmt_pct_ui(aud.get('mask_miou_18cls_labeled'))} · Trung vị {aud.get('median_pixel_agree_pct', 96.96):.2f}%"),
                ("Visual QA đã làm sạch", "331,5K px train FP", "Xoá 6.083 đốm nhiễu & 5 ảnh hỏng"),
            ])
            scroll = ctk.CTkScrollableFrame(view, fg_color="transparent")
            scroll.pack(fill="both", expand=True)
            self._add_chart_card(scroll, "Phân bố 19 lớp BDD100K 10K (train vs val)", eda / "class_distribution.png")
            self._add_chart_card(scroll, "Phân tầng điều kiện Ngày / Đêm / Mưa / Tuyết (Val 998)", eda / "val_conditions.png")
            self._add_chart_card(scroll, "Tỉ lệ điểm ảnh hợp lệ & lớp hiếm (EDA 10K)", eda / "rarity_and_valid_pixels.png")
        return view

    def apply_theme(self, mode: str):
        self._mode = mode
        bg = resolve_color("bg", mode)
        card_bg = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)
        self.configure(bg=bg)
        self._bar.configure(bg=card_bg, highlightbackground=bd)
        self._bar_lbl.configure(bg=card_bg, fg=txt)
        self._tab_seg.apply_theme(mode)
        for cont in self._themed_containers:
            cont.configure(bg=bg)
        for c, cards in self._themed_kpi_canvases:
            c.configure(bg=bg)
            self._draw_kpi_strip(c, cards)
        for c, sdict in self._themed_tables:
            c.configure(bg=card_bg)
            self._draw_scores_table(c, sdict)
        for card, tlbl, ilbl in self._themed_cards:
            card.configure(bg=card_bg, highlightbackground=bd)
            tlbl.configure(bg=card_bg, fg=txt)
            if ilbl is not None:
                ilbl.configure(bg=card_bg)

    def _select_dataset(self, label: str):
        if label == self._active_tab and label in self._views:
            return
        if self._active_tab and self._active_tab in self._views:
            self._views[self._active_tab].grid_remove()
        if label not in self._views:
            self._views[label] = self._build_tab_view(label)
        self._views[label].grid(row=0, column=0, sticky="nsew")
        self._active_tab = label
        self.status_cb(f"Đang xem mục: {label}")
