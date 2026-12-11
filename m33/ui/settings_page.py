"""Models, Hardware & Packaging Page: Single-Canvas Model Catalog, Live GPU VRAM Control & 1-Click ONNX Export."""

import os
import threading
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk
import torch

from m33.core.config import resolve_path
from m33.inference.engine import InferenceEngine, discover_models
from m33.inference.onnx_export import export_model_to_onnx
from m33.ui.theme import FlatButton, fmt_pct_ui, resolve_color


class SettingsPage(tk.Frame):
    """Ultra-light model inventory (1-canvas table), live GPU VRAM tracker, and 1-click ONNX exporter."""

    def __init__(self, master, engine: InferenceEngine, status_cb):
        self._mode = ctk.get_appearance_mode()
        super().__init__(master, bg=resolve_color("bg", self._mode), highlightthickness=0, bd=0)
        self.engine = engine
        self.status_cb = status_cb
        self._exporting = False
        self._specs = discover_models(include_unavailable=True)
        self._build_ui()

    def _format_hw_summary(self) -> str:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Only"
        total_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        alloc_gb = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
        warm = [k for k in self.engine.specs if self.engine.is_cached(k)]
        warm_txt = ", ".join(warm) if warm else "Chưa nạp"
        return (
            f"Thiết bị: {gpu_name} ({alloc_gb:.2f} / {total_gb:.1f} GB VRAM đang dùng) | "
            f"AMP: {self.engine.amp_dtype} | Đang trong cache: {warm_txt}"
        )

    def on_show(self):
        self.hw_lbl.configure(text=self._format_hw_summary())
        self._draw_table()

    def apply_theme(self, mode: str):
        self._mode = mode
        bg = resolve_color("bg", mode)
        card = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)
        muted = resolve_color("muted", mode)
        self.configure(bg=bg)
        for c in (self._hw_card, self._reg_card):
            c.configure(bg=card, highlightbackground=bd)
        self._btn_row.configure(bg=card)
        self._hw_title.configure(bg=card, fg=txt)
        self._reg_title.configure(bg=card, fg=txt)
        self.hw_lbl.configure(bg=card, fg=muted)
        self.onnx_log.configure(bg=card, fg=muted)
        for b in self._flat_buttons:
            b.apply_theme(mode)
        self._tbl_canvas.configure(bg=card)
        self._draw_table()

    def _build_ui(self):
        m = self._mode
        card = resolve_color("card", m)
        bd = resolve_color("border", m)
        txt = resolve_color("text", m)
        muted = resolve_color("muted", m)

        self._hw_card = tk.Frame(self, bg=card, highlightbackground=bd, highlightthickness=1, bd=0)
        self._hw_card.pack(fill="x", padx=14, pady=(10, 8))
        hw = self._hw_card

        self._hw_title = tk.Label(hw, text="Phần cứng & Quản lý VRAM", font=("Segoe UI", 11, "bold"), bg=card, fg=txt, anchor="w")
        self._hw_title.pack(fill="x", padx=14, pady=(10, 2))
        self.hw_lbl = tk.Label(hw, text=self._format_hw_summary(), font=("Segoe UI", 9), bg=card, fg=muted, anchor="w")
        self.hw_lbl.pack(fill="x", padx=14, pady=(0, 8))

        self._btn_row = tk.Frame(hw, bg=card, highlightthickness=0, bd=0)
        self._btn_row.pack(fill="x", padx=14, pady=(0, 10))
        b_flush = FlatButton(self._btn_row, "🧹 Giải phóng cache VRAM", command=self._flush_vram, tone="surface", padx=12, pady=5)
        b_flush.pack(side="left", padx=(0, 8))
        self.onnx_btn = FlatButton(
            self._btn_row, "📦 Xuất ONNX SegFormer-B5 HD (512×896)", command=self._export_onnx, tone="emerald", padx=14, pady=5
        )
        self.onnx_btn.pack(side="left", padx=(0, 8))
        b_dir = FlatButton(self._btn_row, "📂 Mở thư mục báo cáo", command=self._open_reports_dir, tone="accent", padx=12, pady=5)
        b_dir.pack(side="left")
        self._flat_buttons = [b_flush, self.onnx_btn, b_dir]

        self.onnx_log = tk.Label(
            hw,
            text="Sẵn sàng xuất ONNX & kiểm chứng sai số trên onnxruntime.",
            font=("Segoe UI", 9),
            bg=card,
            fg=muted,
            anchor="w",
            justify="left",
        )
        self.onnx_log.pack(fill="x", padx=14, pady=(0, 10))

        self._reg_card = tk.Frame(self, bg=card, highlightbackground=bd, highlightthickness=1, bd=0)
        self._reg_card.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self._reg_title = tk.Label(
            self._reg_card, text="Danh mục 9 mô hình M33 v8 Ultra đã huấn luyện & đối chứng",
            font=("Segoe UI", 11, "bold"), bg=card, fg=txt, anchor="w",
        )
        self._reg_title.pack(fill="x", padx=14, pady=(10, 6))

        self._tbl_canvas = tk.Canvas(self._reg_card, bg=card, highlightthickness=0, bd=0)
        self._tbl_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self._tbl_canvas.bind("<Configure>", lambda _e: self._draw_table())

    def _draw_table(self):
        c = self._tbl_canvas
        w = max(720, c.winfo_width() if c.winfo_width() > 40 else 1120)
        c.delete("all")

        mode = self._mode
        card_bg = resolve_color("card", mode)
        surf = resolve_color("surface", mode)
        bd = resolve_color("border", mode)
        txt = resolve_color("text", mode)
        muted = resolve_color("muted", mode)
        em = resolve_color("emerald", mode)
        em_soft = resolve_color("emerald_soft", mode)
        acc = resolve_color("accent", mode)

        headers = ["Mô hình", "Tham số", "Size", "Single", "TTA", "Trạng thái", "Khuyến nghị sử dụng"]
        weights = [0.27, 0.065, 0.075, 0.068, 0.068, 0.094, 0.36]
        xs = [0.0]
        for wt in weights:
            xs.append(xs[-1] + w * wt)

        hdr_h = 30
        row_h = 44
        c.create_rectangle(0, 0, w, hdr_h, fill=surf, outline=bd, width=1)
        for ci, htxt in enumerate(headers):
            anc = "w" if ci in (0, 5, 6) else "e"
            tx = xs[ci] + 8 if anc == "w" else xs[ci + 1] - 8
            c.create_text(tx, hdr_h * 0.5, text=htxt, anchor=anc, font=("Segoe UI", 9, "bold"), fill=txt)

        for r_i, spec in enumerate(self._specs):
            y0 = hdr_h + r_i * row_h
            y1 = y0 + row_h
            is_flagship = spec.key == "v8_ultra_5fam"
            is_warm = self.engine.is_cached(spec.key)
            rbg = em_soft if is_flagship else (surf if r_i % 2 == 1 else card_bg)
            c.create_rectangle(0, y0, w, y1, fill=rbg, outline="")

            if is_warm:
                st_txt, st_col = "● Đang nạp GPU", acc
            elif spec.available:
                st_txt, st_col = "✅ Sẵn sàng", em
            else:
                st_txt, st_col = "⏳ Chưa có", muted

            vals = [
                ("★ " + spec.display_name) if is_flagship else spec.display_name,
                f"{spec.params_m:.1f}M",
                f"{spec.input_size[0]}×{spec.input_size[1]}",
                fmt_pct_ui(spec.miou_single),
                fmt_pct_ui(spec.miou_tta),
                st_txt,
                spec.recommended_for,
            ]
            cy = (y0 + y1) * 0.5
            for ci, v in enumerate(vals):
                anc = "w" if ci in (0, 5, 6) else "e"
                tx = xs[ci] + 8 if anc == "w" else xs[ci + 1] - 8
                bold = is_flagship or ci in (0, 4) or (ci == 5 and is_warm)
                fg = st_col if ci == 5 else (em if (is_flagship and ci in (0, 3, 4)) else txt)
                max_w_px = max(80, int(xs[ci + 1] - xs[ci] - 14))
                c.create_text(
                    tx,
                    cy,
                    text=v,
                    anchor=anc,
                    width=(max_w_px if ci in (0, 6) else 0),
                    font=("Segoe UI", 9, "bold" if bold else "normal"),
                    fill=fg,
                )

    def _flush_vram(self):
        self.engine.clear_cache()
        alloc = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
        self.on_show()
        self.status_cb(f"Đã giải phóng toàn bộ model khỏi GPU cache (VRAM đang dùng: {alloc:.2f} GB).")

    def _open_reports_dir(self):
        p = resolve_path("reports/studies")
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(p))

    def _export_onnx(self):
        if self._exporting:
            return
        src = resolve_path("checkpoints/studies/student-v8-segformer-b5-hd/pilot_student/best")
        if not (src / "model.safetensors").is_file():
            messagebox.showwarning("Thiếu checkpoint", f"Không tìm thấy {src}")
            return
        out = resolve_path("exports/segformer_b5_v8_512x896.onnx")
        self._exporting = True
        self.onnx_btn.configure(state="disabled", text="Đang xuất & kiểm chứng ONNX…")
        self.onnx_log.configure(text="Đang xuất SegFormer-B5 HD sang ONNX (opset 17) và kiểm chứng bằng onnxruntime…")

        def _worker():
            try:
                info = export_model_to_onnx(src, out, input_size=(512, 896), opset=17, verify_ort=True)
                msg = (
                    f"✅ Đã xuất thành công: {info['onnx_path']} ({info['size_mb']} MB) | "
                    f"ORT ({info.get('ort_provider', 'N/A')}): max_diff={info.get('max_abs_diff', '—')} | "
                    f"khớp argmax={info.get('argmax_agreement_pct', '—')}% | {info.get('ort_ms_per_image', '—')} ms/ảnh"
                )
                self.after(0, lambda m=msg: self._on_onnx_done(m, None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_onnx_done(None, e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_onnx_done(self, msg, err):
        self._exporting = False
        self.onnx_btn.configure(state="normal", text="📦 Xuất ONNX SegFormer-B5 HD (512×896)")
        if err:
            self.onnx_log.configure(text=f"❌ Lỗi xuất ONNX: {err}", fg=resolve_color("danger", self._mode))
            self.status_cb(f"Lỗi xuất ONNX: {err}")
        else:
            self.onnx_log.configure(text=msg, fg=resolve_color("emerald", self._mode))
            self.status_cb(msg)
