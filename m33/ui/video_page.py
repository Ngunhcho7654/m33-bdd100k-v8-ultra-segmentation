"""Video & Webcam Page: Thread-Safe Live Playback, Temporal EMA Smoothing, Sample BDD100K Clip & MP4 Export."""

import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from m33.core.config import read_json, resolve_path
from m33.core.ego_filter import EgoHoodTemporalTracker
from m33.inference.engine import InferenceEngine, mask_class_coverage
from m33.inference.video import TemporalEMASmoother, compose_video_frame, open_video_writer, process_video_file
from m33.ui.theme import COLORS, FastSegmentedBar, FlatButton, resolve_color

LAYOUT_MAP = {
    "Overlay": "overlay",
    "Song song": "side_by_side",
    "Mask màu": "mask_only",
}
EGO_MODE_MAP = {
    "Tắt": "off",
    "Tự động": "auto",
    "Cắt đáy": "manual",
}


def build_bdd100k_sample_video(out_path: Path, n_scenes: int = 4, frames_per_scene: int = 12) -> Path:
    """Create a smooth driving demo MP4 from real BDD100K Val images (pan + scene cuts) to test Temporal EMA."""
    out_path = resolve_path(out_path)
    split_p = resolve_path("data/splits/bdd10k_val_locked.json")
    rows = []
    if split_p.is_file():
        data = read_json(split_p)
        cand = list(data.get("eval_rows", []))[: max(1, n_scenes * 8)]
        if cand and resolve_path(cand[0]["image"]).is_file():
            rows = cand
    if not rows:
        demo_p = resolve_path("assets/demo_samples/manifest.json")
        if demo_p.is_file():
            rows = [r for r in read_json(demo_p).get("samples", []) if resolve_path(r["image"]).is_file()]
    if not rows:
        raise FileNotFoundError("Không tìm thấy ảnh BDD100K Val hoặc assets/demo_samples để tạo video mẫu.")

    picked = [rows[i * max(1, len(rows) // n_scenes)] for i in range(min(n_scenes, len(rows)))]
    w, h = 960, 540
    writer, _ = open_video_writer(out_path, w, h, 12.0)
    try:
        for row in picked:
            bgr = cv2.imread(str(resolve_path(row["image"])))
            if bgr is None:
                continue
            src_h, src_w = bgr.shape[:2]
            # Gentle horizontal & zoom Ken-Burns pan across each real driving frame
            for f_i in range(frames_per_scene):
                t = f_i / max(1, frames_per_scene - 1)
                zoom = 1.0 + 0.08 * t
                cw, ch = int(src_w / zoom), int(src_h / zoom)
                x0 = int((src_w - cw) * (0.2 + 0.6 * t))
                y0 = int((src_h - ch) * 0.5)
                crop = bgr[y0 : y0 + ch, x0 : x0 + cw]
                writer.write(cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR))
    finally:
        writer.release()
    return out_path


class VideoPage(tk.Frame):
    """Thread-safe video file playback, MP4 export, BDD100K demo clip, and webcam segmentation with Temporal EMA."""

    def __init__(self, master, engine: InferenceEngine, status_cb):
        self._mode = ctk.get_appearance_mode()
        super().__init__(master, bg=resolve_color("bg", self._mode), highlightthickness=0, bd=0)
        self.engine = engine
        self.status_cb = status_cb

        self.specs = self.engine.available_specs()
        self.key_by_label = {s.display_name: s.key for s in self.specs}
        self.model_labels = list(self.key_by_label.keys())
        default_vid = next((lbl for lbl in self.model_labels if "SegFormer-B5" in lbl), self.model_labels[0] if self.model_labels else "")

        self.video_path: Path | None = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._preview_ref = None
        self._preview_pending = False

        # Plain thread-safe Python mirrors of Tk controls (workers NEVER call tk.Variable.get()!)
        self._live_ema: bool = True
        self._live_alpha: float = 0.35
        self._live_opacity: float = 0.48
        self._live_layout: str = "overlay"
        self._live_ego_mode: str = "auto"
        self._live_ego_pct: float = 14.0

        self._build_ui(default_vid)

    def _build_ui(self, default_model_lbl: str):
        m = self._mode
        card_col = resolve_color("card", m)
        bd_col = resolve_color("border", m)
        txt_col = resolve_color("text", m)
        muted_col = resolve_color("muted", m)

        self._cards: list[tk.Frame] = []
        self._rows: list[tk.Frame] = []
        self._labels: list[tuple[tk.Label, str]] = []
        self._flat_buttons: list[FlatButton] = []
        self._seg_bars: list[FastSegmentedBar] = []

        def _mk_lbl(parent, text, *, bold=False, color_key="text", size=9, width=0, anchor="w"):
            lb = tk.Label(
                parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"),
                bg=card_col, fg=resolve_color(color_key, m), anchor=anchor, width=width,
            )
            self._labels.append((lb, color_key))
            return lb

        def _mk_btn(parent, text, cmd, *, tone="accent", state="normal", padx=9):
            b = FlatButton(parent, text, command=cmd, tone=tone, state=state, padx=padx, pady=4)
            self._flat_buttons.append(b)
            return b

        def _mk_seg(parent, values, var, *, command=None, width=None):
            s = FastSegmentedBar(parent, values, variable=var, command=command, width=width, height=26)
            self._seg_bars.append(s)
            return s

        ctrl = tk.Frame(self, bg=card_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
        ctrl.pack(fill="x", padx=12, pady=(8, 6))
        self._cards.append(ctrl)

        # Row 1: Model + Resolution + Layout
        r1 = tk.Frame(ctrl, bg=card_col, highlightthickness=0, bd=0)
        r1.pack(fill="x", padx=10, pady=(8, 4))
        self._rows.append(r1)

        _mk_lbl(r1, "Mô hình:", bold=True).pack(side="left", padx=(0, 4))
        self.model_var = ctk.StringVar(value=default_model_lbl)
        ctk.CTkComboBox(r1, values=self.model_labels, variable=self.model_var, width=295, state="readonly").pack(side="left", padx=(0, 8))

        _mk_lbl(r1, "Size:", bold=True).pack(side="left", padx=(0, 4))
        self.res_var = ctk.StringVar(value="512×896")
        _mk_seg(r1, ["384×672", "512×896", "Gốc HD"], self.res_var, width=210).pack(side="left", padx=(0, 8))

        _mk_lbl(r1, "Bố cục:", bold=True).pack(side="left", padx=(0, 4))
        self.layout_var = ctk.StringVar(value="Overlay")
        _mk_seg(r1, ["Overlay", "Song song", "Mask màu"], self.layout_var, command=self._on_layout_change, width=230).pack(side="left")

        # Row 2: EMA Controls + Action Buttons
        r2 = tk.Frame(ctrl, bg=card_col, highlightthickness=0, bd=0)
        r2.pack(fill="x", padx=10, pady=(4, 4))
        self._rows.append(r2)

        self.ema_enabled = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            r2, text="EMA", width=72, variable=self.ema_enabled, font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_ema_toggle,
        ).pack(side="left", padx=(0, 4))

        self.alpha_var = ctk.DoubleVar(value=0.35)
        self.alpha_lbl = _mk_lbl(r2, "α=0.35", width=6)
        self.alpha_lbl.pack(side="left")
        ctk.CTkSlider(
            r2, from_=0.0, to=0.65, variable=self.alpha_var, width=82, command=self._on_alpha_change
        ).pack(side="left", padx=(2, 8))

        _mk_lbl(r2, "Độ phủ:").pack(side="left", padx=(0, 2))
        self.opacity_var = ctk.DoubleVar(value=0.48)
        ctk.CTkSlider(
            r2, from_=0.0, to=1.0, variable=self.opacity_var, width=72, command=self._on_opacity_change
        ).pack(side="left", padx=(0, 10))

        self.pick_btn = _mk_btn(r2, "Chọn MP4…", self._pick_video, tone="accent")
        self.pick_btn.pack(side="left", padx=3)
        self.sample_btn = _mk_btn(r2, "🎞 Video mẫu Val", self._run_sample_video, tone="surface")
        self.sample_btn.pack(side="left", padx=3)
        self.play_btn = _mk_btn(r2, "▶ Phát Live", self._start_video_live, tone="emerald")
        self.play_btn.pack(side="left", padx=3)
        self.export_btn = _mk_btn(r2, "💾 Xuất MP4", self._start_video_export, tone="accent")
        self.export_btn.pack(side="left", padx=3)
        self.webcam_btn = _mk_btn(r2, "📷 Webcam", self._start_webcam, tone="sky")
        self.webcam_btn.pack(side="left", padx=3)
        self.stop_btn = _mk_btn(r2, "■ Dừng", self.stop_active, tone="danger", state="disabled")
        self.stop_btn.pack(side="right", padx=(4, 0))

        # Row 3: Temporal Ego-Vehicle Hood Suppression Controls
        r3 = tk.Frame(ctrl, bg=card_col, highlightthickness=0, bd=0)
        r3.pack(fill="x", padx=10, pady=(2, 8))
        self._rows.append(r3)
        _mk_lbl(r3, "Ẩn mũi xe:", bold=True).pack(side="left", padx=(0, 6))
        self.ego_mode_var = ctk.StringVar(value="Tự động")
        _mk_seg(r3, ["Tắt", "Tự động", "Cắt đáy"], self.ego_mode_var, command=self._on_ego_mode_change, width=195).pack(side="left", padx=(0, 10))
        _mk_lbl(r3, "Đáy:").pack(side="left", padx=(0, 4))
        self.ego_pct_var = ctk.DoubleVar(value=14.0)
        self.ego_pct_lbl = _mk_lbl(r3, "14%", bold=True, width=4, anchor="e")
        self.ego_pct_lbl.pack(side="left")
        ctk.CTkSlider(
            r3, from_=4.0, to=28.0, number_of_steps=24, variable=self.ego_pct_var, width=100, command=self._on_ego_pct_change
        ).pack(side="left", padx=(2, 12))
        _mk_lbl(
            r3, "Tự động ổn định vùng mũi xe theo thời gian (EMA) & tự reset khi chuyển cảnh", color_key="muted"
        ).pack(side="left", fill="x", expand=True)

        # Preview card
        prev_card = tk.Frame(self, bg=card_col, highlightbackground=bd_col, highlightthickness=1, bd=0)
        prev_card.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self._cards.append(prev_card)

        self.info_lbl = tk.Label(
            prev_card,
            text="Chọn video MP4, nhấn 🎞 Video mẫu Val để thử ngay Temporal EMA Smoothing, hoặc nhấn 📷 Webcam.",
            font=("Segoe UI", 9), bg=card_col, fg=muted_col, anchor="w",
        )
        self.info_lbl.pack(fill="x", padx=12, pady=(8, 4))

        self.progress = ctk.CTkProgressBar(prev_card, height=6)
        self.progress.set(0.0)
        self.progress.pack(fill="x", padx=12, pady=(0, 8))

        self.preview_lbl = tk.Label(
            prev_card,
            text="Khung xem trước Video / Webcam thời gian thực",
            bg=card_col,
            fg=muted_col,
            font=("Segoe UI", 10),
            bd=0,
            highlightthickness=0,
        )
        self.preview_lbl.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def apply_theme(self, mode: str):
        self._mode = mode
        bg = resolve_color("bg", mode)
        card = resolve_color("card", mode)
        bd = resolve_color("border", mode)
        muted = resolve_color("muted", mode)
        self.configure(bg=bg)
        for c in self._cards:
            c.configure(bg=card, highlightbackground=bd)
        for r in self._rows:
            r.configure(bg=card)
        for lb, ck in self._labels:
            lb.configure(bg=card, fg=resolve_color(ck, mode))
        for b in self._flat_buttons:
            b.apply_theme(mode)
        for s in self._seg_bars:
            s.apply_theme(mode)
        self.info_lbl.configure(bg=card, fg=muted)
        self.preview_lbl.configure(bg=card, fg=muted)

    # Main-thread callbacks mirroring controls into thread-safe Python attributes
    def _on_ema_toggle(self):
        self._live_ema = bool(self.ema_enabled.get())

    def _on_alpha_change(self, val):
        self._live_alpha = float(val)
        self.alpha_lbl.configure(text=f"α={self._live_alpha:.2f}")

    def _on_opacity_change(self, val):
        self._live_opacity = float(val)

    def _on_layout_change(self, val):
        self._live_layout = LAYOUT_MAP.get(val, "overlay")

    def _on_ego_mode_change(self, val):
        self._live_ego_mode = EGO_MODE_MAP.get(val, "auto")

    def _on_ego_pct_change(self, val):
        self._live_ego_pct = float(val)
        self.ego_pct_lbl.configure(text=f"{int(round(self._live_ego_pct))}%")
        if self.ego_mode_var.get() != "Cắt đáy":
            self.ego_mode_var.set("Cắt đáy")
            self._live_ego_mode = "manual"

    def _resolve_size_override(self):
        v = self.res_var.get()
        if "384" in v:
            return (384, 672)
        if "512" in v:
            return (512, 896)
        return None

    def _show_first_frame(self, path: Path):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self.info_lbl.configure(text=f"Không mở được video: {path.name}", fg=resolve_color("danger", self._mode))
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        cap.release()
        txt = f"Video: {path.name} ({w}×{h} · {fps:.1f} FPS · {cnt} khung) — Nhấn ▶ Phát Live hoặc 💾 Xuất MP4."
        if ok:
            self._update_preview(frame, txt, 0.0)
        else:
            self.info_lbl.configure(text=txt, fg=resolve_color("text", self._mode))

    def _pick_video(self):
        p = filedialog.askopenfilename(
            title="Chọn tệp video",
            filetypes=[("Video", "*.mp4;*.avi;*.mov;*.mkv"), ("Tất cả", "*.*")],
        )
        if not p:
            return
        self.video_path = Path(p)
        self._show_first_frame(self.video_path)

    def _run_sample_video(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        try:
            sample_p = resolve_path("outputs/sample_bdd100k_drive.mp4")
            if not sample_p.is_file() or sample_p.stat().st_size < 1024:
                self.status_cb("Đang tạo video mẫu 48 khung từ ảnh thật BDD100K Val…")
                self.update_idletasks()
                build_bdd100k_sample_video(sample_p, n_scenes=4, frames_per_scene=12)
            self.video_path = sample_p
            self._show_first_frame(sample_p)
            self._start_video_live()
        except Exception as exc:
            messagebox.showerror("Lỗi tạo video mẫu", str(exc))

    def _set_running(self, running: bool):
        st = "disabled" if running else "normal"
        for b in (self.pick_btn, self.sample_btn, self.play_btn, self.export_btn, self.webcam_btn):
            b.configure(state=st)
        self.stop_btn.configure(state="normal" if running else "disabled")

    def stop_active(self):
        self._stop_event.set()
        self.status_cb("Đang dừng luồng Video/Webcam…")

    def _schedule_preview(self, bgr_frame, status_text: str, prog: float | None = None):
        if self._preview_pending:
            return
        self._preview_pending = True
        frame_copy = bgr_frame.copy()
        self.after(0, lambda f=frame_copy, t=status_text, p=prog: self._update_preview(f, t, p))

    def _update_preview(self, bgr_frame, status_text: str, prog: float | None = None):
        self._preview_pending = False
        fh, fw = bgr_frame.shape[:2]
        avail_w = self.preview_lbl.winfo_width() - 12
        avail_h = self.preview_lbl.winfo_height() - 12
        max_w = avail_w if avail_w >= 240 else 980
        max_h = avail_h if avail_h >= 160 else 520
        scale = min(max_w / max(1, fw), max_h / max(1, fh))
        nw = max(32, int(round(fw * scale)))
        nh = max(32, int(round(fh * scale)))
        # Fast OpenCV linear resize BEFORE BGR->RGB conversion + native PhotoImage (zero CTkImage wrapper overhead!)
        resized_bgr = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._preview_ref = photo
        self.preview_lbl.configure(text="", image=photo)
        self.info_lbl.configure(text=status_text, fg=resolve_color("text", self._mode))
        if prog is not None:
            self.progress.set(max(0.0, min(1.0, prog)))

    def _start_video_live(self):
        if self.video_path is None:
            self._pick_video()
            if self.video_path is None:
                return
        m_key = self.key_by_label[self.model_var.get()]
        sz_ov = self._resolve_size_override()
        vid_p = self.video_path

        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)
        self.status_cb(f"Đang phát trực tiếp {vid_p.name} bằng {m_key}…")

        def _worker():
            cap = cv2.VideoCapture(str(vid_p))
            if not cap.isOpened():
                self.after(0, lambda: self._on_finished(None, f"Không mở được video: {vid_p}"))
                return
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            smoother = TemporalEMASmoother(alpha=self._live_alpha if self._live_ema else 0.0)
            ego_tracker = EgoHoodTemporalTracker()
            idx = 0
            try:
                while not self._stop_event.is_set():
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    idx += 1
                    eff_alpha = self._live_alpha if self._live_ema else 0.0
                    smoother.alpha = eff_alpha
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    res = self.engine.predict_image(
                        Image.fromarray(rgb), m_key, tta_mode="single", input_size_override=sz_ov, return_probs=True
                    )
                    prev_cuts = smoother.scene_cuts_detected
                    mask = smoother.update(res.probs, frame_rgb=rgb)
                    ego_mode = self._live_ego_mode
                    mask, hidden_pct = ego_tracker.apply(
                        mask,
                        rgb,
                        mode=ego_mode,
                        manual_bottom_pct=self._live_ego_pct,
                        scene_cut=(smoother.scene_cuts_detected > prev_cuts),
                    )
                    top3 = ", ".join(f"{r['name']} {r['pct']:.0f}%" for r in mask_class_coverage(mask, top_k=3))
                    hood_hud = f" | Hood -{hidden_pct:.0f}%" if hidden_pct > 0 else (f" | Hood:{ego_mode}" if ego_mode != "off" else "")
                    hud = (
                        f"LIVE | {m_key} | {res.fps:.1f} FPS | EMA a={eff_alpha:.2f} | Cut:{smoother.scene_cuts_detected}{hood_hud}",
                        f"Top: {top3}",
                    )
                    out_bgr = compose_video_frame(
                        rgb, mask, layout=self._live_layout, opacity=self._live_opacity, hud_lines=hud
                    )
                    txt = (
                        f"Phát Live [{idx}/{total}] · {m_key} · {res.fps:.1f} FPS · "
                        f"EMA α={eff_alpha:.2f} (cảnh: {smoother.scene_cuts_detected}) · Ẩn mũi xe: {hidden_pct:.1f}% · VRAM {res.vram_gb:.2f} GB"
                    )
                    self._schedule_preview(out_bgr, txt, idx / total)
                done_msg = f"Đã phát xong {idx}/{total} khung ({vid_p.name}) · Chuyển cảnh tự reset EMA: {smoother.scene_cuts_detected}."
                self.after(0, lambda m=done_msg: self._on_finished(m, None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_finished(None, e))
            finally:
                cap.release()

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _start_video_export(self):
        if self.video_path is None:
            self._pick_video()
            if self.video_path is None:
                return
        out = filedialog.asksaveasfilename(
            title="Chọn nơi lưu video MP4 kết quả",
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4")],
            initialfile=f"{self.video_path.stem}_m33_v8_ultra.mp4",
        )
        if not out:
            return

        m_key = self.key_by_label[self.model_var.get()]
        alpha = self._live_alpha if self._live_ema else 0.0
        layout = self._live_layout
        opacity = self._live_opacity
        ego_mode = self._live_ego_mode
        ego_pct = self._live_ego_pct
        sz_ov = self._resolve_size_override()
        vid_p = self.video_path

        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)
        self.status_cb(f"Đang xử lý & xuất MP4 bằng {m_key} (EMA α={alpha:.2f}, Hood={ego_mode})…")

        def _worker():
            try:
                def _on_prog(done, total, bgr, fps):
                    if done == 1 or done % 2 == 0 or done == total:
                        txt = f"Đang xuất MP4 [{done}/{total}] | {fps:.1f} FPS | {m_key} | EMA α={alpha:.2f} | Hood={ego_mode}"
                        self._schedule_preview(bgr, txt, done / max(1, total))

                summary = process_video_file(
                    self.engine,
                    vid_p,
                    Path(out),
                    m_key,
                    tta_mode="single",
                    temporal_alpha=alpha,
                    layout=layout,
                    opacity=opacity,
                    ego_hood_mode=ego_mode,
                    ego_bottom_pct=ego_pct,
                    input_size_override=sz_ov,
                    progress_cb=_on_prog,
                    stop_event=self._stop_event,
                )
                msg = (
                    f"Hoàn tất xuất MP4 ({summary['codec']}): {summary['frames_processed']} khung "
                    f"| Trung bình {summary['avg_fps']:.1f} FPS | Reset cảnh: {summary['scene_cuts_reset']} | {out}"
                )
                self.after(0, lambda m=msg: self._on_finished(m, None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_finished(None, e))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _start_webcam(self):
        m_key = self.key_by_label[self.model_var.get()]
        sz_ov = self._resolve_size_override()
        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)
        self.status_cb(f"Đang dò Webcam (Camera 0) cho {m_key}…")

        def _worker():
            cap = None
            for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
                c = cv2.VideoCapture(0, backend)
                if c.isOpened():
                    ok, _ = c.read()
                    if ok:
                        cap = c
                        break
                c.release()
            if cap is None:
                err_msg = (
                    "Không tìm thấy Webcam vật lý trên máy (Camera 0 không phản hồi).\n"
                    "Gợi ý: Nhấn nút '🎞 Video mẫu Val' hoặc 'Chọn MP4…' để thử nghiệm Video + Temporal EMA Smoothing ngay."
                )
                self.after(0, lambda e=err_msg: self._on_finished(None, e))
                return

            smoother = TemporalEMASmoother(alpha=self._live_alpha if self._live_ema else 0.0)
            ego_tracker = EgoHoodTemporalTracker()
            try:
                while not self._stop_event.is_set():
                    ok, frame_bgr = cap.read()
                    if not ok:
                        time.sleep(0.05)
                        continue
                    eff_alpha = self._live_alpha if self._live_ema else 0.0
                    smoother.alpha = eff_alpha
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    res = self.engine.predict_image(
                        Image.fromarray(rgb), m_key, tta_mode="single", input_size_override=sz_ov, return_probs=True
                    )
                    prev_cuts = smoother.scene_cuts_detected
                    mask = smoother.update(res.probs, frame_rgb=rgb)
                    ego_mode = self._live_ego_mode
                    mask, hidden_pct = ego_tracker.apply(
                        mask,
                        rgb,
                        mode=ego_mode,
                        manual_bottom_pct=self._live_ego_pct,
                        scene_cut=(smoother.scene_cuts_detected > prev_cuts),
                    )
                    top3 = ", ".join(f"{r['name']} {r['pct']:.0f}%" for r in mask_class_coverage(mask, top_k=3))
                    hood_hud = f" | Hood -{hidden_pct:.0f}%" if hidden_pct > 0 else (f" | Hood:{ego_mode}" if ego_mode != "off" else "")
                    hud = (f"WEBCAM LIVE | {m_key} | {res.fps:.1f} FPS | EMA a={eff_alpha:.2f}{hood_hud}", f"Top: {top3}")
                    out_bgr = compose_video_frame(
                        rgb, mask, layout=self._live_layout, opacity=self._live_opacity, hud_lines=hud
                    )
                    txt = f"Webcam Live · {m_key} · {res.fps:.1f} FPS · EMA α={eff_alpha:.2f} · Ẩn mũi xe: {hidden_pct:.1f}% · VRAM {res.vram_gb:.2f} GB"
                    self._schedule_preview(out_bgr, txt, None)
                self.after(0, lambda: self._on_finished("Đã dừng Webcam Live.", None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_finished(None, e))
            finally:
                cap.release()

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_finished(self, msg, err):
        self._set_running(False)
        if err:
            self.info_lbl.configure(text=err.replace("\n", " "), fg=resolve_color("danger", self._mode))
            self.status_cb(f"Thông báo Video/Webcam: {err.splitlines()[0]}")
            messagebox.showwarning("Video / Webcam", err)
        elif msg:
            self.info_lbl.configure(text=msg, fg=resolve_color("text", self._mode))
            self.status_cb(msg)
