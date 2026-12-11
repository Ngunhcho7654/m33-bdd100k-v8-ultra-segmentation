"""Unified Multi-Architecture Inference Engine & Model Registry for M33 v3."""

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from m33.core.config import PROJECT_ROOT, read_json, resolve_path
from m33.core.labels import CLASSES, CLASSES_VI, IGNORE, PALETTE
from m33.evaluation.metrics import BoundaryF1Metrics, SegmentationMetrics
from m33.models.loader import load_model, resolve_amp_dtype, select_device
from m33.models.tta import predict_probs


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str
    source: str
    input_size: tuple[int, int]
    params_m: float
    miou_single: float | None
    miou_tta: float | None
    bf1_tta: float | None
    recommended_for: str
    available: bool


@dataclass
class PredictionResult:
    model_key: str
    tta_mode: str
    input_size: tuple[int, int]
    mask: np.ndarray
    probs: torch.Tensor | None
    latency_ms: float
    fps: float
    vram_gb: float
    coverage: list[dict]


def _has_valid_checkpoint(path_str: str) -> bool:
    p = resolve_path(path_str)
    if not p.is_dir():
        return False
    ens_file = p / "ensemble.json"
    if ens_file.is_file():
        try:
            spec = read_json(ens_file)
            members = spec.get("members") or []
            return bool(members) and all(
                (resolve_path(m["path"]) / "model.safetensors").is_file() for m in members
            )
        except Exception:
            return False
    return (p / "config.json").is_file() and (p / "model.safetensors").is_file()


def _load_study_score(summary_rel: str, entry_key: str):
    p = resolve_path(summary_rel)
    if not p.is_file():
        return None
    try:
        data = read_json(p)
        return (data.get("scores") or {}).get(entry_key)
    except Exception:
        return None


def _load_pilot_miou(study_name: str, filename: str = "pilot_student.json") -> float | None:
    p = resolve_path(f"reports/studies/{study_name}/{filename}")
    if not p.is_file():
        return None
    try:
        data = read_json(p)
        return (data.get("conditions") or {}).get("all", {}).get("miou")
    except Exception:
        return None


def discover_models(include_unavailable: bool = False) -> list[ModelSpec]:
    """Discover all trained M33 v8 Ultra checkpoints and Baseline with verified 998-Val benchmark metrics."""
    raw_catalog = [
        dict(
            key="v8_ultra_5fam",
            display_name="v8 Ultra 5-Family HD Ensemble (9 Models · Chốt M33)",
            family="5-Family Ensemble (EoMT-1024 + DINOv3-EoMT + DINOv2-L + B5 + ConvNeXt-L)",
            source="checkpoints/studies/student-v8-ultra-ensemble-hd/pilot_student/best",
            input_size=(576, 1024),
            params_m=1960.0,
            miou_single=_load_pilot_miou("student-v8-ultra-ensemble-hd", "pilot_student.json"),
            miou_tta=_load_pilot_miou("student-v8-ultra-ensemble-hd", "pilot_student_tta.json"),
            bf1_tta=None,
            recommended_for="Độ chính xác cao nhất toàn dự án (70,26% TTA / 70,01% Single · 18c 73,47%)",
        ),
        dict(
            key="v8_eomt_large_1024",
            display_name="EoMT-Large 1024 · CVPR 2025 v8-HD (319M)",
            family="CVPR 2025 Masked-Attention Query ViT-L (2-Tile 1024p)",
            source="checkpoints/studies/student-v8-eomt-large-1024/pilot_student/best",
            input_size=(704, 1280),
            params_m=319.0,
            miou_single=_load_pilot_miou("student-v8-eomt-large-1024", "pilot_student.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="Mô hình đơn mạnh nhất (69,18% Single-Pass · 18c 72,92% · cực sắc vật nhỏ)",
        ),
        dict(
            key="v8_master_7model",
            display_name="v8 Master 7-Model Cross-Gen Ensemble (3 Họ)",
            family="3-Family Cross-Gen Ensemble (v8 + v6/v7 Shared DINOv2 Stem)",
            source="checkpoints/studies/student-v8-master-ensemble-hd/pilot_student/best",
            input_size=(576, 1024),
            params_m=1326.0,
            miou_single=_load_pilot_miou("student-v8-master-ensemble-hd", "pilot_student.json"),
            miou_tta=_load_pilot_miou("student-v8-master-ensemble-hd", "pilot_student_tta.json"),
            bf1_tta=None,
            recommended_for="Đối chứng tiền nhiệm trước bước nhảy EoMT 2025 (68,37% TTA)",
        ),
        dict(
            key="v8_tri_658m",
            display_name="v8 Tri-Arch 658M Pure v8 Ensemble (3 Họ)",
            family="Pure v8 3-Family Ensemble (SegFormer-B5 + ConvNeXt-L + DINOv2-L)",
            source="checkpoints/studies/student-v8-tri-ensemble-658m-hd/pilot_student/best",
            input_size=(576, 1024),
            params_m=658.2,
            miou_single=_load_pilot_miou("student-v8-tri-ensemble-658m-hd", "pilot_student.json"),
            miou_tta=_load_pilot_miou("student-v8-tri-ensemble-658m-hd", "pilot_student_tta.json"),
            bf1_tta=None,
            recommended_for="Đối chứng Data-Centric 1-đổi-1 với v6 658M (68,00% vs 67,28%)",
        ),
        dict(
            key="v8_eomt_dinov3_large",
            display_name="EoMT-DINOv3-Large 512 · Meta 2025 v8-HD (315M)",
            family="Meta 2025 DINOv3-L Gram-Anchored EoMT (0% Cityscapes)",
            source="checkpoints/studies/student-v8-eomt-dinov3-large/pilot_student/best",
            input_size=(576, 1024),
            params_m=314.8,
            miou_single=_load_pilot_miou("student-v8-eomt-dinov3-large", "pilot_student.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="Mô hình đơn mạnh #2 (66,22% · 0% Cityscapes · mạnh road/bus/night)",
        ),
        dict(
            key="v8_dinov2_large",
            display_name="DINOv2-Large UPerNet v8-HD (339M)",
            family="Self-Supervised Foundation ViT-L + UPerNet",
            source="checkpoints/studies/student-v8-dinov2-large-hd/pilot_student/best",
            input_size=(560, 1008),
            params_m=338.7,
            miou_single=_load_pilot_miou("student-v8-dinov2-large-hd", "pilot_student.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="Chuyên gia lớp hiếm train (11,16%) & fence/bus trên dữ liệu v8 (65,18%)",
        ),
        dict(
            key="v8_segformer_b5",
            display_name="SegFormer-B5 v8-HD (85M · Nhanh cho Video/ONNX)",
            family="Hierarchical MixVisionTransformer (MiT-B5)",
            source="checkpoints/studies/student-v8-segformer-b5-hd/pilot_student/best",
            input_size=(576, 1024),
            params_m=84.6,
            miou_single=_load_pilot_miou("student-v8-segformer-b5-hd", "pilot_student.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="Nhanh & gọn nhất cho Video/Webcam & xuất ONNX (84,6M · 64,52%)",
        ),
        dict(
            key="v8_convnext_large",
            display_name="ConvNeXt-Large UPerNet v8-HD (234M)",
            family="Pure Modern CNN (7×7 Depthwise) + UPerNet",
            source="checkpoints/studies/student-v8-convnext-large-hd/pilot_student/best",
            input_size=(576, 1024),
            params_m=234.9,
            miou_single=_load_pilot_miou("student-v8-convnext-large-hd", "pilot_student.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="CNN thuần mạnh cảnh ban đêm (55,54%) & xe đạp (64,01%)",
        ),
        dict(
            key="baseline_segformer_b0",
            display_name="Baseline M33 · SegFormer-B0 Cityscapes (0-shot)",
            family="Hierarchical MixVisionTransformer (MiT-B0 · Pretrained)",
            source="nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
            input_size=(448, 768),
            params_m=3.8,
            miou_single=_load_pilot_miou("student-v8-ultra-ensemble-hd", "baseline.json"),
            miou_tta=None,
            bf1_tta=None,
            recommended_for="Mốc nền M33 trước khi fine-tune trên BDD100K (45,14%)",
        ),
    ]

    specs = []
    for item in raw_catalog:
        src = item["source"]
        if src.startswith("checkpoints/"):
            avail = _has_valid_checkpoint(src)
        else:
            # HuggingFace Baseline SegFormer-B0 (~15 MB) is always runnable (uses offline cache if present, else auto-downloads!)
            avail = True
        if avail or include_unavailable:
            specs.append(ModelSpec(available=avail, **item))
    return specs


def mask_class_coverage(mask: np.ndarray, top_k: int | None = None) -> list[dict]:
    """Compute per-class pixel count and percentage coverage from a predicted or GT uint8 mask."""
    total = max(1, int((mask != IGNORE).sum()))
    counts = np.bincount(mask.ravel(), minlength=256)[: len(CLASSES)]
    rows = []
    for cid, cnt in enumerate(counts):
        c_int = int(cnt)
        if c_int > 0:
            rows.append({
                "id": cid,
                "name": CLASSES[cid],
                "name_vi": CLASSES_VI[CLASSES[cid]],
                "pixels": c_int,
                "pct": 100.0 * c_int / total,
                "color": tuple(int(v) for v in PALETTE[cid]),
            })
    rows.sort(key=lambda r: r["pixels"], reverse=True)
    return rows[:top_k] if top_k is not None else rows


def evaluate_prediction_vs_gt(gt_mask: np.ndarray, pred_mask: np.ndarray, boundary_tol: int = 4) -> dict:
    """Compute single-image mIoU, Pixel Accuracy, FW-IoU, Boundary F1, and per-class IoU against GT."""
    m = SegmentationMetrics()
    m.update(gt_mask, pred_mask)
    s = m.summarize()
    bf = BoundaryF1Metrics(tolerance_px=boundary_tol)
    bf.update(gt_mask, pred_mask)
    bf1 = bf.summarize().get("mean_bf1")
    present_classes = {
        c: d["iou"]
        for c, d in s["classes"].items()
        if d["gt_pixels"] > 0 or d["pred_pixels"] > 0
    }
    return {
        "miou": s["miou"],
        "miou_18": s["miou_18_no_train"],
        "fw_iou": s["fw_iou"],
        "pixel_accuracy": s["pixel_accuracy"],
        "boundary_f1": bf1,
        "per_class_iou": present_classes,
    }


def render_color_mask(
    mask: np.ndarray,
    active_classes: set[int] | None = None,
    spotlight_class: int | None = None,
) -> Image.Image:
    """Render pure Cityscapes/BDD100K RGB mask (optional class filter or single-class spotlight)."""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask != IGNORE
    if active_classes is not None:
        valid = valid & np.isin(mask, list(active_classes))
    if spotlight_class is not None:
        dim = valid & (mask != spotlight_class)
        if dim.any():
            out[dim] = (PALETTE[mask[dim]].astype(np.float32) * 0.20).astype(np.uint8)
        hi = valid & (mask == spotlight_class)
        if hi.any():
            out[hi] = PALETTE[spotlight_class]
        return Image.fromarray(out)
    if valid.any():
        out[valid] = PALETTE[mask[valid]]
    return Image.fromarray(out)


def render_overlay_np(
    rgb_arr: np.ndarray,
    mask: np.ndarray,
    opacity: float = 0.50,
    active_classes: set[int] | None = None,
    spotlight_class: int | None = None,
) -> np.ndarray:
    """Fast numpy overlay blend supporting optional single-class spotlight (operates cleanly at any display scale)."""
    rgb = rgb_arr.copy()
    valid = mask != IGNORE
    if active_classes is not None:
        valid = valid & np.isin(mask, list(active_classes))
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if spotlight_class is not None:
        rgb = (rgb.astype(np.float32) * 0.34).astype(np.uint8)
        hi = valid & (mask == spotlight_class)
        if hi.any():
            hi_alpha = max(alpha, 0.72)
            base_hi = rgb_arr[hi].astype(np.float32)
            rgb[hi] = ((1.0 - hi_alpha) * base_hi + hi_alpha * PALETTE[spotlight_class]).astype(np.uint8)
        return rgb
    if valid.any() and alpha > 0.0:
        rgb[valid] = ((1.0 - alpha) * rgb[valid] + alpha * PALETTE[mask[valid]]).astype(np.uint8)
    return rgb


def render_overlay(
    image: Image.Image | np.ndarray,
    mask: np.ndarray,
    opacity: float = 0.50,
    active_classes: set[int] | None = None,
    spotlight_class: int | None = None,
) -> Image.Image:
    """Blend RGB image with semantic segmentation palette mask."""
    rgb_arr = image if isinstance(image, np.ndarray) else np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = render_overlay_np(
        rgb_arr, mask, opacity=opacity, active_classes=active_classes, spotlight_class=spotlight_class
    )
    return Image.fromarray(out)


def render_error_map(
    image: Image.Image | np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    opacity: float = 0.60,
    spotlight_class: int | None = None,
) -> Image.Image:
    """Highlight correct pixels in emerald green and misclassified pixels in crimson red (ignoring 255)."""
    rgb = (image.copy() if isinstance(image, np.ndarray) else np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    valid = gt_mask != IGNORE
    if spotlight_class is not None:
        focus = valid & ((gt_mask == spotlight_class) | (pred_mask == spotlight_class))
        rgb[~focus] = (rgb[~focus].astype(np.float32) * 0.32).astype(np.uint8)
        valid = focus
    correct = valid & (gt_mask == pred_mask)
    wrong = valid & (gt_mask != pred_mask)
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if correct.any():
        rgb[correct] = ((1.0 - alpha * 0.45) * rgb[correct] + (alpha * 0.45) * np.array([16, 185, 129])).astype(np.uint8)
    if wrong.any():
        rgb[wrong] = ((1.0 - alpha) * rgb[wrong] + alpha * np.array([239, 68, 68])).astype(np.uint8)
    return Image.fromarray(rgb)


def render_diff_map(
    image: Image.Image | np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    opacity: float = 0.65,
    spotlight_class: int | None = None,
) -> Image.Image:
    """Highlight pixels where Model B changed prediction relative to Model A (amber tint + B's palette)."""
    rgb = (image.copy() if isinstance(image, np.ndarray) else np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    changed = mask_a != mask_b
    if spotlight_class is not None:
        changed = changed & ((mask_a == spotlight_class) | (mask_b == spotlight_class))
    # Dim unchanged area slightly so diffs pop immediately
    rgb[~changed] = (rgb[~changed].astype(np.float32) * 0.55).astype(np.uint8)
    if changed.any():
        valid_b = changed & (mask_b != IGNORE)
        if valid_b.any():
            rgb[valid_b] = ((1.0 - opacity) * rgb[valid_b] + opacity * PALETTE[mask_b[valid_b]]).astype(np.uint8)
    return Image.fromarray(rgb)


def render_split_comparison(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    split_ratio: float = 0.50,
    left_label: str = "A",
    right_label: str = "B",
) -> Image.Image:
    """Fast interactive A|B curtain wipe composite with crisp vertical divider and corner pills."""
    h, w = left_rgb.shape[:2]
    ratio = float(np.clip(split_ratio, 0.02, 0.98))
    x = max(1, min(w - 1, int(round(w * ratio))))
    out = right_rgb.copy()
    out[:, :x] = left_rgb[:, :x]

    # Subtle dark halo + crisp bright vertical wipe divider
    x_l = max(0, x - 2)
    x_r = min(w, x + 3)
    out[:, x_l:x_r] = (out[:, x_l:x_r].astype(np.float32) * 0.35).astype(np.uint8)
    out[:, max(0, x - 1) : min(w, x + 1)] = (248, 250, 252)

    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    cy = h // 2
    r = max(11, min(16, h // 26))
    draw.ellipse((x - r, cy - r, x + r, cy + r), fill=(15, 23, 42), outline=(248, 250, 252), width=2)
    draw.text((x - 7, cy - 6), "<>", fill=(248, 250, 252))

    # Compact semi-opaque-looking corner tags
    if left_label:
        lw = min(w // 2 - 12, max(60, len(left_label) * 7 + 16))
        draw.rounded_rectangle((10, 10, 10 + lw, 34), radius=6, fill=(15, 23, 42))
        draw.text((18, 16), left_label[: max(6, (lw - 14) // 7)], fill=(248, 250, 252))
    if right_label:
        rw = min(w // 2 - 12, max(60, len(right_label) * 7 + 16))
        draw.rounded_rectangle((w - rw - 10, 10, w - 10, 34), radius=6, fill=(16, 185, 129))
        draw.text((w - rw - 2, 16), right_label[: max(6, (rw - 14) // 7)], fill=(15, 23, 42))
    return img


def compose_comparison_panel(
    panels: list[tuple[str, Image.Image]],
    *,
    footer_text: str = "",
    tile_width: int = 480,
) -> Image.Image:
    """Assemble clean horizontal comparison strip with slate header and optional footer."""
    if not panels:
        raise ValueError("Cần ít nhất 1 panel ảnh để ghép.")
    ref = panels[0][1]
    tile_h = max(1, int(round(ref.height * tile_width / max(1, ref.width))))
    head_h = 34
    foot_h = 28 if footer_text else 8
    canvas = Image.new("RGB", (tile_width * len(panels), head_h + tile_h + foot_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, pimg) in enumerate(panels):
        x0 = idx * tile_width
        draw.text((x0 + 10, 9), str(title), fill=(248, 250, 252))
        canvas.paste(pimg.convert("RGB").resize((tile_width, tile_h), Image.Resampling.LANCZOS), (x0, head_h))
    if footer_text:
        draw.text((10, head_h + tile_h + 6), footer_text, fill=(148, 163, 184))
    return canvas


class InferenceEngine:
    """Thread-safe VRAM-aware inference manager supporting all 7 M33 v3 models & Ensemble."""

    def __init__(self, device: str = "auto", max_cached_models: int = 2):
        self.device = select_device(device)
        self.amp_dtype = resolve_amp_dtype("bfloat16", self.device)
        self.max_cached_models = max(1, int(max_cached_models))
        self.specs: dict[str, ModelSpec] = {s.key: s for s in discover_models(include_unavailable=False)}
        self._cache: dict[str, torch.nn.Module] = {}
        self._lru: list[str] = []
        self._lock = threading.Lock()

    def available_specs(self) -> list[ModelSpec]:
        return list(self.specs.values())

    def get_spec(self, model_key: str) -> ModelSpec:
        if model_key not in self.specs:
            raise KeyError(f"Không tìm thấy mô hình '{model_key}'. Khả dụng: {list(self.specs.keys())}")
        return self.specs[model_key]

    def is_cached(self, model_key: str) -> bool:
        with self._lock:
            return model_key in self._cache

    def _is_lightweight(self, model_key: str) -> bool:
        spec = self.specs.get(model_key)
        return spec is not None and spec.params_m <= 20.0

    def _evict_if_needed(self, incoming_key: str):
        # Keep VRAM safe on 12 GB RTX 3060 while letting tiny <=20M Baseline (~15 MB) stay resident alongside heavy models
        if self._is_lightweight(incoming_key):
            return
        cap = 1 if incoming_key in ("v8_ultra_5fam", "v8_master_7model", "v8_tri_658m", "tri_arch_658m") else self.max_cached_models
        heavy_keys = [k for k in self._lru if not self._is_lightweight(k)]
        evicted = False
        while len(heavy_keys) >= cap and heavy_keys:
            old_key = heavy_keys.pop(0)
            if old_key in self._lru:
                self._lru.remove(old_key)
            old_m = self._cache.pop(old_key, None)
            if old_m is not None:
                del old_m
                evicted = True
        if evicted:
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def load(self, model_key: str):
        with self._lock:
            if model_key in self._cache:
                self._lru.remove(model_key)
                self._lru.append(model_key)
                return self._cache[model_key], self.specs[model_key]
            spec = self.get_spec(model_key)
            self._evict_if_needed(model_key)
            model = load_model(spec.source, self.device).eval()
            self._cache[model_key] = model
            self._lru.append(model_key)
            return model, spec

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._lru.clear()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def predict_image(
        self,
        image: Image.Image,
        model_key: str,
        *,
        tta_mode: str = "single",
        input_size_override: tuple[int, int] | None = None,
        return_probs: bool = False,
    ) -> PredictionResult:
        model, spec = self.load(model_key)
        sz = tuple(input_size_override) if input_size_override is not None else spec.input_size
        rgb = image.convert("RGB")
        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            probs = predict_probs(
                model, rgb, sz, self.device, mode=tta_mode, amp_dtype=self.amp_dtype
            )
            mask = probs.argmax(dim=0).cpu().numpy().astype(np.uint8)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                vram_gb = round(float(torch.cuda.max_memory_allocated(self.device) / (1024**3)), 2)
            else:
                vram_gb = 0.0
            elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
            out_probs = probs.detach().cpu() if return_probs else None

        return PredictionResult(
            model_key=model_key,
            tta_mode=tta_mode,
            input_size=sz,
            mask=mask,
            probs=out_probs,
            latency_ms=round(elapsed_ms, 2),
            fps=round(1000.0 / elapsed_ms, 2),
            vram_gb=vram_gb,
            coverage=mask_class_coverage(mask),
        )
