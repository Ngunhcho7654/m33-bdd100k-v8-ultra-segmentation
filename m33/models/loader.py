"""Multi-architecture Semantic Segmentation loader (EoMT-1024, DINOv3-EoMT, SegFormer, DINOv2-UPerNet, ConvNeXt-UPerNet, Ensemble).

Strictly safetensors-safe (CVE-2025-32434 compliant), dual-compatible with NVIDIA CUDA (RTX 3060 12GB+)
and AMD ROCm (RX 7900 XT 20GB), with Per-Class Specialist Routing, N-Way Shared DINOv2 Stem,
High-Res EoMT-1024 Fusion Grid, and Universal Activation Checkpointing.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForSemanticSegmentation,
    Dinov2Backbone,
    Dinov2Config,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)

try:
    from transformers import EomtDinov3ForUniversalSegmentation, EomtForUniversalSegmentation
except ImportError:
    EomtForUniversalSegmentation = None
    EomtDinov3ForUniversalSegmentation = None

from m33.core.config import CACHE_DIR, resolve_path
from m33.core.labels import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ID2LABEL = {idx: name for idx, name in enumerate(CLASSES)}
LABEL2ID = {name: idx for idx, name in enumerate(CLASSES)}
IS_ROCM = bool(getattr(torch.version, "hip", None))


def _disable_hf_kernels(model):
    """Disable transformers 5.x remote Hub kernelize() calls on .train()/.eval()."""
    for mod in model.modules():
        if hasattr(mod, "_use_kernels") or hasattr(mod, "use_kernels"):
            try:
                mod._use_kernels = False
                mod._kernels_mode = None
            except Exception:
                pass
    return model


def patch_batchnorm_safe(model):
    """Disable HF remote kernels, safely handle 1x1 spatial BatchNorm, and route ROCm BatchNorm to native ATen."""
    _disable_hf_kernels(model)
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not getattr(mod, "_m33_bn_patched", False):
            def _patched_fwd(x, _m=mod):
                if _m.training and (x.numel() // max(1, x.shape[1])) <= 1:
                    if IS_ROCM:
                        return torch.native_batch_norm(
                            x, _m.weight, _m.bias, _m.running_mean, _m.running_var, False, 0.0, _m.eps
                        )[0]
                    return F.batch_norm(x, _m.running_mean, _m.running_var, _m.weight, _m.bias, False, 0.0, _m.eps)
                if not IS_ROCM:
                    return nn.modules.batchnorm._BatchNorm.forward(_m, x)
                exp_avg = 0.0 if _m.momentum is None else float(_m.momentum)
                if _m.training and _m.track_running_stats:
                    if _m.num_batches_tracked is not None:
                        _m.num_batches_tracked.add_(1)
                        if _m.momentum is None:
                            exp_avg = 1.0 / float(_m.num_batches_tracked)
                bn_training = _m.training or (_m.running_mean is None and _m.running_var is None)
                return torch.native_batch_norm(
                    x,
                    _m.weight,
                    _m.bias,
                    _m.running_mean if (not _m.training or _m.track_running_stats) else None,
                    _m.running_var if (not _m.training or _m.track_running_stats) else None,
                    bn_training,
                    exp_avg,
                    _m.eps,
                )[0]

            mod.forward = _patched_fwd
            mod._m33_bn_patched = True
    return model


def select_device(requested="auto"):
    """Universal hardware selector: NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, or CPU."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã chọn CUDA/GPU nhưng không tìm thấy GPU khả dụng.")
        return torch.device("cuda")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Đã chọn MPS nhưng không tìm thấy Apple Silicon GPU khả dụng.")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(requested="bfloat16", device=None):
    """Select bfloat16 on Ampere/RDNA3+ GPUs when requested, otherwise float16."""
    if device is not None and device.type != "cuda":
        return None
    req = (requested or "bfloat16").lower()
    if req in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if req in ("fp16", "float16"):
        return torch.float16
    return None


def image_to_tensor(image, input_size):
    height, width = int(input_size[0]), int(input_size[1])
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _slug(source):
    return str(source).strip().replace("/", "__").replace("\\", "__")


def model_stride_divisor(model) -> int:
    """Return required spatial divisor (14 for DINOv2 ViT-14 backbones, 32 otherwise)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 32
    bb = getattr(cfg, "backbone_config", None)
    mtype = str(getattr(bb, "model_type", "") or getattr(cfg, "model_type", "")).lower()
    if "dinov2" in mtype:
        return int(getattr(bb, "patch_size", 14) or 14)
    return 32


def align_pixel_values(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Ensure spatial (H, W) match backbone patch/stage divisor (14 for DINOv2, 32 for SegFormer/ConvNeXt)."""
    if isinstance(model, (EnsembleSegmenter, EomtSemanticWrapper)):
        return pixel_values
    div = model_stride_divisor(model)
    h, w = pixel_values.shape[-2:]
    nh = max(div * 4, int(round(h / div)) * div)
    nw = max(div * 4, int(round(w / div)) * div)
    if nh == h and nw == w:
        return pixel_values
    return F.interpolate(pixel_values, size=(nh, nw), mode="bilinear", align_corners=False)


class EomtSemanticWrapper(nn.Module):
    """Wraps CVPR 2025 EoMT / Meta 2025 DINOv3-EoMT for 19-class semantic training & aspect-preserving 2-tile eval."""

    def __init__(self, eomt_model: nn.Module, eomt_kind: str = "eomt"):
        super().__init__()
        self.eomt = eomt_model
        self.eomt_kind = str(eomt_kind)
        n_cls = len(CLASSES)
        if getattr(self.eomt, "class_predictor", None) is not None and self.eomt.class_predictor.out_features != (n_cls + 1):
            in_f = int(self.eomt.class_predictor.in_features)
            new_head = nn.Linear(in_f, n_cls + 1)
            nn.init.normal_(new_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(new_head.bias)
            self.eomt.class_predictor = new_head
            self.eomt.config.num_labels = n_cls
            if getattr(self.eomt, "criterion", None) is not None and hasattr(self.eomt.criterion, "empty_weight"):
                ew_old = self.eomt.criterion.empty_weight
                ew = torch.ones(n_cls + 1, dtype=ew_old.dtype, device=ew_old.device)
                ew[-1] = float(getattr(self.eomt.config, "no_object_weight", 0.1))
                self.eomt.criterion.register_buffer("empty_weight", ew)
                self.eomt.criterion.num_classes = n_cls
        self.eomt.config.id2label = dict(ID2LABEL)
        self.eomt.config.label2id = dict(LABEL2ID)
        self.image_size = int(getattr(self.eomt.config, "image_size", 512))
        self.config = SimpleNamespace(
            model_type="eomt_semantic_wrapper",
            eomt_kind=self.eomt_kind,
            image_size=self.image_size,
            num_labels=n_cls,
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
        )

    def _sem_probs_square(self, pv_sq: torch.Tensor) -> torch.Tensor:
        S = self.image_size
        if pv_sq.shape[-2:] != (S, S):
            pv_sq = F.interpolate(pv_sq, size=(S, S), mode="bilinear", align_corners=False)
        target_dtype = next(self.eomt.parameters()).dtype
        if pv_sq.dtype != target_dtype and not torch.is_autocast_enabled():
            pv_sq = pv_sq.to(dtype=target_dtype)
        out = self.eomt(pixel_values=pv_sq)
        cls_p = F.softmax(out.class_queries_logits.float(), dim=-1)[..., :-1]
        msk_p = out.masks_queries_logits.float().sigmoid()
        sem = torch.einsum("bqc,bqhw->bchw", cls_p, msk_p)
        return sem / (sem.sum(dim=1, keepdim=True) + 1e-6)

    def forward(self, pixel_values: torch.Tensor):
        S = self.image_size
        b, _, h, w = pixel_values.shape
        if self.training or h == w:
            sem = self._sem_probs_square(pixel_values)
            return SimpleNamespace(logits=torch.log(sem + 1e-6))

        if w >= h:
            sh = S
            sw = max(S, int(round(S * (w / float(h)))))
            pv = F.interpolate(pixel_values, size=(sh, sw), mode="bilinear", align_corners=False)
            n_tiles = max(2, int(np.ceil(sw / float(S)))) if sw > S else 1
            offsets = [0] if n_tiles == 1 else [int(round(i * (sw - S) / float(n_tiles - 1))) for i in range(n_tiles)]
            acc, cnt = None, None
            for x0 in offsets:
                tile_p = self._sem_probs_square(pv[:, :, :, x0 : x0 + S])
                qh, qw = tile_p.shape[-2:]
                if acc is None:
                    qw_full = max(qw, int(round(sw * (qw / float(S)))))
                    acc = tile_p.new_zeros((b, tile_p.shape[1], qh, qw_full))
                    cnt = tile_p.new_zeros((1, 1, 1, qw_full))
                qx0 = min(acc.shape[-1] - qw, int(round(x0 * (qw / float(S)))))
                acc[:, :, :, qx0 : qx0 + qw] += tile_p
                cnt[:, :, :, qx0 : qx0 + qw] += 1.0
            sem = acc / cnt.clamp(min=1.0)
        else:
            sw = S
            sh = max(S, int(round(S * (h / float(w)))))
            pv = F.interpolate(pixel_values, size=(sh, sw), mode="bilinear", align_corners=False)
            n_tiles = max(2, int(np.ceil(sh / float(S)))) if sh > S else 1
            offsets = [0] if n_tiles == 1 else [int(round(i * (sh - S) / float(n_tiles - 1))) for i in range(n_tiles)]
            acc, cnt = None, None
            for y0 in offsets:
                tile_p = self._sem_probs_square(pv[:, :, y0 : y0 + S, :])
                qh, qw = tile_p.shape[-2:]
                if acc is None:
                    qh_full = max(qh, int(round(sh * (qh / float(S)))))
                    acc = tile_p.new_zeros((b, tile_p.shape[1], qh_full, qw))
                    cnt = tile_p.new_zeros((1, 1, qh_full, 1))
                qy0 = min(acc.shape[-2] - qh, int(round(y0 * (qh / float(S)))))
                acc[:, :, qy0 : qy0 + qh, :] += tile_p
                cnt[:, :, qy0 : qy0 + qh, :] += 1.0
            sem = acc / cnt.clamp(min=1.0)

        sem = sem / (sem.sum(dim=1, keepdim=True) + 1e-6)
        return SimpleNamespace(logits=torch.log(sem + 1e-6))

    def save_pretrained(self, directory: str, safe_serialization: bool = True):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.eomt.save_pretrained(str(out), safe_serialization=safe_serialization)
        meta = {
            "kind": "eomt_semantic_wrapper",
            "eomt_kind": self.eomt_kind,
            "image_size": self.image_size,
            "num_labels": len(CLASSES),
        }
        (out / "eomt_wrapper.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class EnsembleSegmenter(nn.Module):
    """Multi-Architecture Probability Ensemble supporting Per-Class Routing, Shared DINOv2 Stem, and High-Res EoMT Grid."""

    def __init__(
        self,
        members_spec: list[dict],
        device: torch.device,
        base_input_size=(576, 1024),
        tta_scales: list | None = None,
    ):
        super().__init__()
        self.models = nn.ModuleList()
        self.weights: list[float] = []
        self.member_names: list[str] = []
        self.member_input_sizes: list[tuple[int, int] | None] = []
        self.base_input_size = (int(base_input_size[0]), int(base_input_size[1]))
        self.tta_scales = [tuple(int(v) for v in sc) for sc in tta_scales] if tta_scales else None

        weight_dtype = None
        if device.type == "cuda":
            weight_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.weight_dtype = weight_dtype

        n_cls = len(CLASSES)
        rows_w = []
        self.has_per_class_weights = False
        for m in members_spec:
            m_path = resolve_path(m["path"])
            sub = load_model(str(m_path), device).eval()
            for p in sub.parameters():
                p.requires_grad_(False)
            if weight_dtype is not None:
                sub = sub.to(dtype=weight_dtype)
            self.models.append(sub)
            cw = m.get("class_weights")
            if cw is not None and len(cw) == n_cls:
                rows_w.append([max(0.0, float(v)) for v in cw])
                self.has_per_class_weights = True
            else:
                wr = max(0.0, float(m.get("weight", 1.0)))
                rows_w.append([wr] * n_cls)
            self.member_names.append(m.get("arch", m_path.parent.parent.name))
            msz = m.get("input_size")
            self.member_input_sizes.append((int(msz[0]), int(msz[1])) if msz else None)

        w_mat = torch.tensor(rows_w, dtype=torch.float32, device=device)
        col_sum = w_mat.sum(dim=0, keepdim=True).clamp(min=1e-8)
        w_mat = w_mat / col_sum
        self.weights = [float(w_mat[i].mean().item()) for i in range(len(members_spec))]
        self.register_buffer("_weight_matrix", w_mat.view(len(members_spec), n_cls, 1, 1), persistent=False)
        self._shared_dino_group = self._detect_shared_dino_group()
        self._max_eomt_size = max(
            (int(getattr(sub, "image_size", 0)) for sub in self.models if isinstance(sub, EomtSemanticWrapper)),
            default=0,
        )

        self.config = SimpleNamespace(
            model_type="ensemble_segmenter",
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            num_labels=n_cls,
            members=self.member_names,
        )

    def _detect_shared_dino_group(self):
        """Detect 2+ UPerNet-DINOv2 members sharing bit-identical frozen prefix layers (0.0 diff, ~1.6x faster)."""
        dino_indices = []
        for idx, sub in enumerate(self.models):
            if self.member_input_sizes[idx] is not None:
                continue
            cfg = getattr(sub, "config", None)
            bb_cfg = getattr(cfg, "backbone_config", None)
            if (
                str(getattr(cfg, "model_type", "")).lower() == "upernet"
                and "dinov2" in str(getattr(bb_cfg, "model_type", "")).lower()
                and list(getattr(bb_cfg, "out_indices", [])) == [6, 12, 18, 24]
                and hasattr(sub, "backbone")
                and hasattr(sub, "decode_head")
            ):
                dino_indices.append(idx)
        if len(dino_indices) < 2:
            return None

        anchor = dino_indices[0]
        bb0 = self.models[anchor].backbone
        sd0 = dict(bb0.named_parameters())
        n_layers = len(bb0.encoder.layer)

        group = [anchor]
        min_shared = n_layers
        for j in dino_indices[1:]:
            sdj = dict(self.models[j].backbone.named_parameters())
            emb_same = all(
                (k in sdj and float((p0.float() - sdj[k].float()).abs().max().item()) == 0.0)
                for k, p0 in sd0.items()
                if k.startswith("embeddings.")
            )
            if not emb_same:
                continue
            n_sh = 0
            for l_idx in range(n_layers):
                prefix = f"encoder.layer.{l_idx}."
                same = all(
                    (k in sdj and float((p0.float() - sdj[k].float()).abs().max().item()) == 0.0)
                    for k, p0 in sd0.items()
                    if k.startswith(prefix)
                )
                if same:
                    n_sh = l_idx + 1
                else:
                    break
            if n_sh >= 12:
                group.append(j)
                min_shared = min(min_shared, n_sh)

        return (tuple(group), min_shared) if len(group) >= 2 else None

    @staticmethod
    def _forward_shared_dino_group(subs: list, n_shared: int, pv: torch.Tensor):
        bb0 = subs[0].backbone
        hs = bb0.embeddings(pv)
        shared_taps = []
        for idx in range(n_shared):
            out = bb0.encoder.layer[idx](hs)
            hs = out[0] if isinstance(out, tuple) else out
            if (idx + 1) in (6, 12, 18, 24):
                shared_taps.append(hs)

        n_total = len(bb0.encoder.layer)
        b, _, h_img, w_img = pv.shape
        gh, gw = h_img // 14, w_img // 14

        def _to_maps(bb, taps):
            maps = []
            for t in taps:
                tn = bb.layernorm(t)[:, 1:, :]
                maps.append(tn.transpose(1, 2).contiguous().view(b, -1, gh, gw))
            return tuple(maps)

        outputs = []
        for sub in subs:
            bb = sub.backbone
            hs_i, taps_i = hs, list(shared_taps)
            for idx in range(n_shared, n_total):
                out = bb.encoder.layer[idx](hs_i)
                hs_i = out[0] if isinstance(out, tuple) else out
                if (idx + 1) in (6, 12, 18, 24):
                    taps_i.append(hs_i)
            outputs.append(sub.decode_head(_to_maps(bb, taps_i)).float())
        return outputs

    def forward(self, pixel_values: torch.Tensor):
        h, w = pixel_values.shape[-2:]
        scale_h = float(h) / float(max(1, self.base_input_size[0]))
        scale_w = float(w) / float(max(1, self.base_input_size[1]))
        grid_hw = (max(32, h // 4), max(32, w // 4))
        if self._max_eomt_size > 0:
            s_q = max(32, self._max_eomt_size // 4)
            if w >= h:
                eh, ew = s_q, max(s_q, int(round(s_q * (w / float(max(1, h))))))
            else:
                ew, eh = s_q, max(s_q, int(round(s_q * (h / float(max(1, w))))))
            grid_hw = (max(grid_hw[0], eh), max(grid_hw[1], ew))

        prob_acc = None
        shared_logits = {}
        if self._shared_dino_group is not None:
            grp_indices, n_sh = self._shared_dino_group
            active_grp = [idx for idx in grp_indices if float(self._weight_matrix[idx].max().item()) > 0.0]
            if len(active_grp) >= 2:
                subs = [self.models[idx] for idx in active_grp]
                pv_d = align_pixel_values(subs[0], pixel_values)
                dt_d = next(subs[0].parameters()).dtype
                if pv_d.dtype != dt_d:
                    pv_d = pv_d.to(dtype=dt_d)
                outs = self._forward_shared_dino_group(subs, n_sh, pv_d)
                for idx, lg in zip(active_grp, outs):
                    shared_logits[idx] = lg

        for idx, (sub, msz) in enumerate(zip(self.models, self.member_input_sizes)):
            w_vec = self._weight_matrix[idx]
            if float(w_vec.max().item()) <= 0.0:
                continue
            if idx in shared_logits:
                logits = shared_logits[idx]
            else:
                pv = pixel_values
                if msz is not None and not isinstance(sub, EomtSemanticWrapper):
                    div = model_stride_divisor(sub)
                    th = max(div * 4, int(round((msz[0] * scale_h) / div)) * div)
                    tw = max(div * 4, int(round((msz[1] * scale_w) / div)) * div)
                    if pv.shape[-2:] != (th, tw):
                        pv = F.interpolate(pv, size=(th, tw), mode="bilinear", align_corners=False)
                else:
                    pv = align_pixel_values(sub, pv)
                sub_dtype = next(sub.parameters()).dtype
                if pv.dtype != sub_dtype:
                    pv = pv.to(dtype=sub_dtype)
                logits = sub(pixel_values=pv).logits.float()
            if logits.shape[-2:] != grid_hw:
                logits = F.interpolate(logits, size=grid_hw, mode="bilinear", align_corners=False)
            probs = F.softmax(logits, dim=1)
            term = probs * w_vec.unsqueeze(0)
            prob_acc = term if prob_acc is None else (prob_acc + term)

        if self.has_per_class_weights:
            prob_acc = prob_acc / prob_acc.sum(dim=1, keepdim=True).clamp(min=1e-7)

        fused_logits = torch.log(prob_acc.clamp(min=1e-7))
        return SimpleNamespace(logits=fused_logits)


def _find_cached_hf_files(source, revision=None):
    """Locate cached config.json and model.safetensors (including refs/pr/* and hub/) inside CACHE_DIR."""
    for base in (CACHE_DIR, CACHE_DIR / "hub"):
        repo_dir = base / ("models--" + str(source).replace("/", "--"))
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue

        cfg_candidates = []
        if revision:
            cfg_candidates.append(snapshots_dir / revision / "config.json")
        cfg_candidates.extend(sorted(snapshots_dir.glob("*/config.json")))
        cfg_path = next((p for p in cfg_candidates if p.is_file()), None)

        st_candidates = []
        if revision:
            st_candidates.append(snapshots_dir / revision / "model.safetensors")
        pr_refs = repo_dir / "refs" / "refs" / "pr"
        if pr_refs.is_dir():
            for ref_file in sorted(pr_refs.iterdir()):
                if ref_file.is_file():
                    sha = ref_file.read_text(encoding="utf-8").strip()
                    if sha:
                        st_candidates.append(snapshots_dir / sha / "model.safetensors")
        st_candidates.extend(sorted(snapshots_dir.glob("*/model.safetensors")))
        st_path = next((p for p in st_candidates if p.is_file()), None)
        if cfg_path is not None and st_path is not None:
            return cfg_path, st_path
    return None, None


def _download_safetensors_files(source, revision=None):
    """Download config.json and model.safetensors cleanly (falling back to open HF auto-conversion PRs)."""
    from huggingface_hub import HfApi, hf_hub_download

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg_file = Path(
        hf_hub_download(repo_id=source, filename="config.json", revision=revision, cache_dir=str(CACHE_DIR))
    )

    st_file = None
    try:
        st_file = Path(
            hf_hub_download(repo_id=source, filename="model.safetensors", revision=revision, cache_dir=str(CACHE_DIR))
        )
    except Exception:
        api = HfApi()
        for disc in api.get_repo_discussions(repo_id=source, discussion_type="pull_request"):
            pr_ref = f"refs/pr/{disc.num}"
            try:
                st_file = Path(
                    hf_hub_download(repo_id=source, filename="model.safetensors", revision=pr_ref, cache_dir=str(CACHE_DIR))
                )
                break
            except Exception:
                continue

    return cfg_file, st_file


def _load_state_dict_flexible(model, state_dict):
    cur = model.state_dict()
    filtered = {k: v for k, v in state_dict.items() if k in cur and cur[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)
    return model


def _load_auto_seg_safetensors(source, revision=None):
    from safetensors.torch import load_file

    local_bundle = CACHE_DIR / "pretrained" / _slug(source)
    if (local_bundle / "config.json").is_file() and (local_bundle / "model.safetensors").is_file():
        return AutoModelForSemanticSegmentation.from_pretrained(str(local_bundle), local_files_only=True)

    # First try HF native from_pretrained from local cache (handles transformers 4.x & 5.x key remapping cleanly!)
    for cdir in (CACHE_DIR, CACHE_DIR / "hub"):
        kw = {"cache_dir": str(cdir), "local_files_only": True}
        if revision:
            kw["revision"] = revision
        try:
            hf_cfg = AutoConfig.from_pretrained(source, **kw)
            extra = {}
            if getattr(hf_cfg, "num_labels", len(CLASSES)) != len(CLASSES):
                hf_cfg.num_labels = len(CLASSES)
                hf_cfg.id2label = dict(ID2LABEL)
                hf_cfg.label2id = dict(LABEL2ID)
                extra["ignore_mismatched_sizes"] = True
            model = AutoModelForSemanticSegmentation.from_pretrained(source, config=hf_cfg, **kw, **extra)
            save_model(model, local_bundle)
            return model
        except OSError:
            continue

    cfg_path, st_path = _find_cached_hf_files(source, revision=revision)
    if cfg_path is None or st_path is None:
        cfg_path, st_path = _download_safetensors_files(source, revision=revision)
    if cfg_path is None or st_path is None:
        return None

    hf_cfg = AutoConfig.from_pretrained(str(cfg_path.parent), local_files_only=True)
    extra = {}
    if getattr(hf_cfg, "num_labels", len(CLASSES)) != len(CLASSES):
        hf_cfg.num_labels = len(CLASSES)
        hf_cfg.id2label = dict(ID2LABEL)
        hf_cfg.label2id = dict(LABEL2ID)
        extra["ignore_mismatched_sizes"] = True
    try:
        model = AutoModelForSemanticSegmentation.from_pretrained(
            str(cfg_path.parent), config=hf_cfg, local_files_only=True, **extra
        )
    except Exception:
        model = AutoModelForSemanticSegmentation.from_config(hf_cfg)
        state = load_file(str(st_path), device="cpu")
        _load_state_dict_flexible(model, state)

    save_model(model, local_bundle)
    return model


def _build_dinov2_upernet(backbone_id: str = "facebook/dinov2-large"):
    from safetensors.torch import load_file

    local_bb = CACHE_DIR / "pretrained" / _slug(backbone_id)
    if (local_bb / "config.json").is_file() and (local_bb / "model.safetensors").is_file():
        bb_cfg = Dinov2Config.from_pretrained(
            str(local_bb), out_indices=[6, 12, 18, 24], reshape_hidden_states=True, local_files_only=True
        )
        pretrained_bb = Dinov2Backbone.from_pretrained(str(local_bb), config=bb_cfg, local_files_only=True)
    else:
        cfg_path, st_path = _find_cached_hf_files(backbone_id)
        if cfg_path is None or st_path is None:
            cfg_path, st_path = _download_safetensors_files(backbone_id)
        if cfg_path is None or st_path is None:
            raise RuntimeError(f"Không thể tải safetensors cho backbone '{backbone_id}'.")

        bb_cfg = Dinov2Config.from_pretrained(
            str(cfg_path.parent), out_indices=[6, 12, 18, 24], reshape_hidden_states=True, local_files_only=True
        )
        pretrained_bb = Dinov2Backbone(bb_cfg)
        state = load_file(str(st_path), device="cpu")
        bb_keys = set(pretrained_bb.state_dict().keys())
        mapped = {k: v for k, v in state.items() if k in bb_keys and pretrained_bb.state_dict()[k].shape == v.shape}
        if len(mapped) < 100:
            raise RuntimeError(f"Nạp trọng số DINOv2 khớp quá ít tensor ({len(mapped)}).")
        pretrained_bb.load_state_dict(mapped, strict=False)
        local_bb.mkdir(parents=True, exist_ok=True)
        pretrained_bb.save_pretrained(str(local_bb), safe_serialization=True)

    up_cfg = UperNetConfig(
        backbone_config=bb_cfg,
        num_labels=len(CLASSES),
        hidden_size=512,
        use_auxiliary_head=False,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
    model = UperNetForSemanticSegmentation(up_cfg)
    model.backbone.load_state_dict(pretrained_bb.state_dict(), strict=True)
    return model


def load_model(source, device, revision=None):
    """Load EoMT-1024, DINOv3-EoMT, SegFormer, UPerNet (DINOv2 / ConvNeXt), or Multi-Arch Ensemble."""
    src_str = str(source)
    src_path = Path(src_str)
    if not src_path.is_dir():
        alt = resolve_path(src_str)
        if alt.is_dir():
            src_path = alt

    if src_path.is_dir():
        ens_file = src_path / "ensemble.json"
        if ens_file.is_file():
            spec = json.loads(ens_file.read_text(encoding="utf-8"))
            missing = [
                m["path"]
                for m in spec.get("members", [])
                if not (resolve_path(m["path"]) / "model.safetensors").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Thiếu {len(missing)} checkpoint thành viên của Ensemble (ví dụ: {missing[0]}).\n"
                    "Chạy lệnh sau để tự động tải trọng số từ GitHub Releases:\n"
                    "  python scripts/download_weights.py --preset ultra"
                )
            tta_sc = spec.get("tta_scales")
            base_sz = tuple(spec.get("base_input_size", tta_sc[0] if tta_sc else (576, 1024)))
            return EnsembleSegmenter(spec["members"], device, base_input_size=base_sz, tta_scales=tta_sc).eval()
        eomt_file = src_path / "eomt_wrapper.json"
        if eomt_file.is_file():
            if EomtForUniversalSegmentation is None:
                raise RuntimeError(
                    "Checkpoint EoMT yêu cầu transformers>=5.0.0 (có EomtForUniversalSegmentation / EomtDinov3ForUniversalSegmentation)."
                )
            meta = json.loads(eomt_file.read_text(encoding="utf-8"))
            ekind = meta.get("eomt_kind", "eomt")
            cls_eomt = EomtDinov3ForUniversalSegmentation if ekind == "eomt_dinov3" else EomtForUniversalSegmentation
            inner = cls_eomt.from_pretrained(str(src_path), local_files_only=True)
            return patch_batchnorm_safe(EomtSemanticWrapper(inner, eomt_kind=ekind)).to(device)
        model = AutoModelForSemanticSegmentation.from_pretrained(str(src_path), local_files_only=True)
        model.config.id2label = dict(ID2LABEL)
        model.config.label2id = dict(LABEL2ID)
        return patch_batchnorm_safe(model).to(device)

    if "eomt" in src_str.lower() and EomtForUniversalSegmentation is not None:
        ekind = "eomt_dinov3" if "dinov3" in src_str.lower() else "eomt"
        cls_eomt = EomtDinov3ForUniversalSegmentation if ekind == "eomt_dinov3" else EomtForUniversalSegmentation
        inner = None
        for cdir in (CACHE_DIR / "hub", CACHE_DIR):
            kw = {"cache_dir": str(cdir)}
            if revision:
                kw["revision"] = revision
            try:
                inner = cls_eomt.from_pretrained(src_str, local_files_only=True, **kw)
                break
            except OSError:
                continue
        if inner is None:
            kw = {"cache_dir": str(CACHE_DIR / "hub")}
            if revision:
                kw["revision"] = revision
            inner = cls_eomt.from_pretrained(src_str, **kw)
        return patch_batchnorm_safe(EomtSemanticWrapper(inner, eomt_kind=ekind)).to(device)

    if src_str in ("dinov2-upernet-large", "facebook/dinov2-large"):
        model = _build_dinov2_upernet("facebook/dinov2-large")
        return patch_batchnorm_safe(model).to(device)

    model = _load_auto_seg_safetensors(src_str, revision=revision)
    if model is None:
        raise RuntimeError(
            f"Không thể nạp trọng số safetensors cho '{src_str}'. Kiểm tra kết nối mạng hoặc cache tại {CACHE_DIR}."
        )

    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    return patch_batchnorm_safe(model).to(device)


def set_model_grad_checkpointing(model, enabled=True):
    """Universal PyTorch activation checkpointing across EoMT, SegFormer, DINOv2-UPerNet, and ConvNeXt-UPerNet."""
    from torch.utils.checkpoint import checkpoint

    # 0. EoMT / DINOv3-EoMT transformer layers (enables 1024x1024 training on 12 GB GPUs like RTX 3060!)
    eomt_inner = getattr(model, "eomt", None)
    if eomt_inner is not None and hasattr(eomt_inner, "layers"):
        for layer in eomt_inner.layers:
            if enabled:
                if not hasattr(layer, "_orig_forward_no_ckpt"):
                    orig_fwd = layer.forward
                    layer._orig_forward_no_ckpt = orig_fwd

                    def _make_eomt_ckpt(module, fn):
                        def _ckpt_fwd(*args, **kwargs):
                            if module.training and torch.is_grad_enabled() and any(
                                isinstance(a, torch.Tensor) and a.requires_grad for a in args
                            ):
                                return checkpoint(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                            return fn(*args, **kwargs)
                        return _ckpt_fwd

                    layer.forward = _make_eomt_ckpt(layer, orig_fwd)
            elif hasattr(layer, "_orig_forward_no_ckpt"):
                layer.forward = layer._orig_forward_no_ckpt
                delattr(layer, "_orig_forward_no_ckpt")
        return

    # 1. SegFormer MiT encoder blocks
    sf_enc = getattr(getattr(model, "segformer", None), "encoder", None)
    if sf_enc is not None and hasattr(sf_enc, "block"):
        for stage in sf_enc.block:
            for blk in stage:
                if enabled:
                    if not hasattr(blk, "_orig_forward_no_ckpt"):
                        orig_fwd = blk.forward
                        blk._orig_forward_no_ckpt = orig_fwd

                        def _make_sf_ckpt(module, fn):
                            def _ckpt_fwd(hidden_states, height, width, output_attentions=False):
                                if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                    return checkpoint(
                                        fn, hidden_states, height, width, output_attentions, use_reentrant=False
                                    )
                                return fn(hidden_states, height, width, output_attentions)
                            return _ckpt_fwd

                        blk.forward = _make_sf_ckpt(blk, orig_fwd)
                elif hasattr(blk, "_orig_forward_no_ckpt"):
                    blk.forward = blk._orig_forward_no_ckpt
                    delattr(blk, "_orig_forward_no_ckpt")
        return

    # 2. UPerNet backbones: DINOv2 (encoder.layer) or ConvNeXt (encoder.stages[*].layers)
    bb_enc = getattr(getattr(model, "backbone", None), "encoder", None)
    if bb_enc is not None and hasattr(bb_enc, "layer"):
        for layer in bb_enc.layer:
            if enabled:
                if not hasattr(layer, "_orig_forward_no_ckpt"):
                    orig_fwd = layer.forward
                    layer._orig_forward_no_ckpt = orig_fwd

                    def _make_dino_ckpt(module, fn):
                        def _ckpt_fwd(hidden_states, head_mask=None):
                            if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                return checkpoint(fn, hidden_states, head_mask, use_reentrant=False)
                            return fn(hidden_states, head_mask)
                        return _ckpt_fwd

                    layer.forward = _make_dino_ckpt(layer, orig_fwd)
            elif hasattr(layer, "_orig_forward_no_ckpt"):
                layer.forward = layer._orig_forward_no_ckpt
                delattr(layer, "_orig_forward_no_ckpt")
        return

    if bb_enc is not None and hasattr(bb_enc, "stages"):
        for stage in bb_enc.stages:
            layers_seq = getattr(stage, "layers", None)
            if layers_seq is None:
                continue
            for layer in layers_seq:
                if enabled:
                    if not hasattr(layer, "_orig_forward_no_ckpt"):
                        orig_fwd = layer.forward
                        layer._orig_forward_no_ckpt = orig_fwd

                        def _make_cn_ckpt(module, fn):
                            def _ckpt_fwd(hidden_states):
                                if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                    return checkpoint(fn, hidden_states, use_reentrant=False)
                                return fn(hidden_states)
                            return _ckpt_fwd

                        layer.forward = _make_cn_ckpt(layer, orig_fwd)
                elif hasattr(layer, "_orig_forward_no_ckpt"):
                    layer.forward = layer._orig_forward_no_ckpt
                    delattr(layer, "_orig_forward_no_ckpt")
        return

    # 3. Generic fallback
    if enabled and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    elif not enabled and hasattr(model, "gradient_checkpointing_disable"):
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass


set_segformer_grad_checkpointing = set_model_grad_checkpointing


def save_model(model, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    return out
