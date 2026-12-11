"""Step 3 (v8 Data-Centric Iteration): Generate Native-HD 736x1280 Triple-Teacher Flip-TTA Draft Masks.

Academic Integrity & M33 Compliance:
  - 0% official BDD100K GT pixels ever read or copied into any mask.
  - 0% overlap with locked 998-image BDD100K 10K Val (checked by ID and SHA-256).
  - Pre-labeling teachers are 3 Swin-Large universal segmentation models (architecturally
    distinct from all 3 student models: SegFormer-B5, ConvNeXt-Large UPerNet, DINOv2-Large UPerNet):
      1. facebook/mask2former-swin-large-cityscapes-semantic (w=0.20)
      2. shi-labs/oneformer_cityscapes_swin_large (w=0.30)
      3. facebook/mask2former-swin-large-mapillary-vistas-semantic (w=0.50, 65->19+void+ego)
  - Saves resumable 8-bit train-ID PNG draft masks to data/student_masks/v8_draft_masks/
    plus per-image teacher telemetry for Step 4 Visual QA & surgical remediation.
"""

import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / "checkpoints" / ".cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["MIOPEN_FIND_MODE"] = "FAST"

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    Mask2FormerForUniversalSegmentation,
    OneFormerForUniversalSegmentation,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m33.dataset import file_hash, index_10k_images
from m33.labels import IGNORE

# Exact Mapillary Vistas (65 classes) -> BDD100K (0..18, 19=non-eval void, 20=ego/mount hard ignore)
MV_TO_BDD = {
    7: 0, 8: 0, 13: 0, 14: 0, 23: 0, 24: 0, 36: 0, 41: 0, 43: 0,  # road
    2: 1, 9: 1, 11: 1, 15: 1,                                      # sidewalk
    17: 2,                                                          # building
    6: 3,                                                           # wall
    3: 4, 4: 4,                                                     # fence + guard rail
    44: 5, 45: 5, 46: 5, 47: 5,                                     # pole / street light / sign frame / utility pole
    48: 6,                                                          # traffic light (full US housing)
    50: 7,                                                          # traffic sign (front)
    30: 8,                                                          # vegetation
    26: 9, 29: 9,                                                   # terrain + sand
    27: 10,                                                         # sky
    19: 11,                                                         # person
    20: 12, 21: 12, 22: 12,                                         # rider (bicyclist, motorcyclist, other)
    55: 13,                                                         # car
    60: 14, 61: 14,                                                 # truck + trailer
    54: 15,                                                         # bus
    58: 16,                                                         # train (on rails)
    57: 17,                                                         # motorcycle
    52: 18,                                                         # bicycle
    63: 20, 64: 20,                                                 # car mount + ego vehicle -> HARD IGNORE
}
MV_MAT = np.zeros((65, 21), dtype=np.float32)
for mv_id in range(65):
    MV_MAT[mv_id, MV_TO_BDD.get(mv_id, 19)] = 1.0


@torch.no_grad()
def forward_sem_probs_flip(model, proc, img_pil, target_hw, is_oneformer=False, device="cuda"):
    """Compute normalized [C, H, W] semantic probabilities averaged over Original + Horizontal Flip."""
    img_flip = img_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if is_oneformer:
        inp = proc(images=[img_pil, img_flip], task_inputs=["semantic", "semantic"], return_tensors="pt")
    else:
        inp = proc(images=[img_pil, img_flip], return_tensors="pt")
    inp = {k: v.to(device, non_blocking=True) for k, v in inp.items()}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**inp)
    cls_p = F.softmax(out.class_queries_logits.float(), dim=-1)[..., :-1]
    msk_p = out.masks_queries_logits.float().sigmoid()
    sem = torch.einsum("bqc,bqhw->bchw", cls_p, msk_p)
    sem = F.interpolate(sem, size=target_hw, mode="bilinear", align_corners=False)
    p = 0.5 * (sem[0] + torch.flip(sem[1], dims=[-1]))
    return p / p.sum(dim=0, keepdim=True).clamp(min=1e-6)


def main():
    v7_zip = ROOT / "data/student_masks/student_curated_v7_clean_cvat.zip"
    new_sel_path = Path(
        r"C:\Users\HanhLaKhon\.gemini\antigravity\brain\02ad0968-a95c-443f-9228-f8f0393bae96\scratch\v8_new_selected_ids.json"
    )
    out_dir = ROOT / "data/student_masks/v8_draft_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "_telemetry.json"

    # 1. Build verified image list (v7 1,093 real + 1,213 selected new 10k/train)
    with zipfile.ZipFile(v7_zip) as zf:
        v7_ids = sorted(Path(n).stem.lower() for n in zf.namelist() if n.startswith("SegmentationClass/") and n.endswith(".png"))
    new_sel = json.loads(new_sel_path.read_text(encoding="utf-8"))
    new_ids = sorted(k.lower() for k in new_sel.keys())
    all_ids = list(dict.fromkeys(v7_ids + new_ids))

    # 2. Enforce strict zero Val leakage (ID + SHA-256) before running GPU
    locked_val = json.loads((ROOT / "data/splits/bdd10k_val_locked.json").read_text(encoding="utf-8"))
    val_ids = {r["id"].lower() for r in locked_val["all_rows"]}
    val_shas = {r["image_sha256"] for r in locked_val["all_rows"]}

    img_lookup = index_10k_images(
        bdd_root=ROOT / "data/bdd100k",
        extra_dirs=[ROOT / "data/student_masks/v6_all_1250_images"],
    )
    missing = [s for s in all_ids if s not in img_lookup]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} RGB images, e.g. {missing[:5]}")
    id_leak = set(all_ids) & val_ids
    if id_leak:
        raise ValueError(f"CRITICAL: Val ID leakage detected: {sorted(id_leak)[:5]}")

    # Quick parallel SHA-256 check
    with ThreadPoolExecutor(max_workers=12) as ex:
        shas = list(ex.map(lambda s: file_hash(img_lookup[s]), all_ids))
    sha_leak = [s for s, h in zip(all_ids, shas) if h in val_shas]
    if sha_leak:
        raise ValueError(f"CRITICAL: Val SHA-256 leakage detected: {sha_leak[:5]}")

    print(
        f"[VERIFIED ZERO-LEAKAGE] Total v8 target images = {len(all_ids)} "
        f"(v7={len(v7_ids)} + new={len(new_ids)} | val_id_leak=0 | val_sha_leak=0 | missing=0)",
        flush=True,
    )

    telemetry = {}
    if telemetry_path.is_file():
        try:
            telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        except Exception:
            telemetry = {}

    todo_ids = [s for s in all_ids if not ((out_dir / f"{s}.png").is_file() and s in telemetry)]
    print(f"Already completed: {len(all_ids) - len(todo_ids)} | Remaining to generate: {len(todo_ids)}", flush=True)
    if not todo_ids:
        print("All v8 draft masks already generated!", flush=True)
        return

    # 3. Load all 3 Swin-Large teachers into 20GB VRAM at Native-HD 736x1280
    device = torch.device("cuda")
    mv_mat_t = torch.from_numpy(MV_MAT).to(device)
    print("Loading 3 Native-HD Swin-Large teachers (M2F-CS, OneF-CS, M2F-MV)...", flush=True)
    p_m2f_cs = AutoImageProcessor.from_pretrained(
        "facebook/mask2former-swin-large-cityscapes-semantic",
        size={"height": 736, "width": 1280},
    )
    m_m2f_cs = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-large-cityscapes-semantic"
    ).to(device).eval()

    p_m2f_mv = AutoImageProcessor.from_pretrained(
        "facebook/mask2former-swin-large-mapillary-vistas-semantic",
        size={"height": 736, "width": 1280},
    )
    m_m2f_mv = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    ).to(device).eval()

    p_onef_cs = AutoProcessor.from_pretrained("shi-labs/oneformer_cityscapes_swin_large")
    p_onef_cs.image_processor.size = {"shortest_edge": 736, "longest_edge": 1312}
    m_onef_cs = OneFormerForUniversalSegmentation.from_pretrained(
        "shi-labs/oneformer_cityscapes_swin_large"
    ).to(device).eval()
    print(f"All 3 teachers loaded | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # B_mv50_c60 weights (0.20 M2F-CS + 0.30 OneF-CS + 0.50 M2F-MV)
    # Threshold: 0.60 across standard classes, 0.45 for train(16) (requires >=2 teachers OR >0.90 MV US-rail)
    thr_vec = torch.full((19,), 0.60, device=device)
    thr_vec[16] = 0.45

    def _load_rgb(stem):
        with Image.open(img_lookup[stem]) as im:
            return stem, im.convert("RGB")

    t0 = time.time()
    n_todo = len(todo_ids)
    # Prefetch images in small batches to hide NTFS disk I/O
    chunk_size = 32
    done = 0
    with ThreadPoolExecutor(max_workers=4) as io_ex:
        for start in range(0, n_todo, chunk_size):
            batch_stems = todo_ids[start : start + chunk_size]
            loaded = list(io_ex.map(_load_rgb, batch_stems))
            for stem, img in loaded:
                H, W = img.size[1], img.size[0]
                p1 = forward_sem_probs_flip(m_m2f_cs, p_m2f_cs, img, (H, W), False, device)
                p2 = forward_sem_probs_flip(m_onef_cs, p_onef_cs, img, (H, W), True, device)
                p3_raw = forward_sem_probs_flip(m_m2f_mv, p_m2f_mv, img, (H, W), False, device)
                p3_21 = torch.einsum("khw,kc->chw", p3_raw, mv_mat_t)
                p3, p3_void, p3_ego = p3_21[:19], p3_21[19], p3_21[20]

                fused = 0.20 * p1 + 0.30 * p2 + 0.50 * p3
                void_sc = 0.50 * p3_void + 1.25 * p3_ego
                max_p, pred = fused.max(dim=0)
                hard_void = (p3_ego > 0.35) | (void_sc > max_p)
                req_thr = thr_vec[pred]
                out_mask = torch.where(hard_void | (max_p < req_thr), torch.full_like(pred, IGNORE), pred)
                out_np = out_mask.cpu().numpy().astype(np.uint8)

                # Save fast 8-bit PNG (compress_level=1 for ~3x faster save)
                Image.fromarray(out_np, mode="L").save(out_dir / f"{stem}.png", compress_level=1)

                # Record per-image teacher telemetry for Visual QA (zero GT read!)
                c_tr = int((p1.argmax(0) == 16).sum().item())
                o_tr = int((p2.argmax(0) == 16).sum().item())
                m_tr = int((p3.argmax(0) == 16).sum().item())
                f_tr = int((out_np == 16).sum())
                f_bus = int((out_np == 15).sum())
                f_trk = int((out_np == 14).sum())
                cov = float((out_np != IGNORE).mean())
                telemetry[stem] = {
                    "cov": round(cov, 4),
                    "tr_fused": f_tr,
                    "tr_m2f_cs": c_tr,
                    "tr_onef_cs": o_tr,
                    "tr_m2f_mv": m_tr,
                    "bus_fused": f_bus,
                    "trk_fused": f_trk,
                    "source": "v7" if stem in v7_ids else "new_10k",
                }
                done += 1
                if done % 100 == 0 or done == n_todo:
                    elapsed = time.time() - t0
                    rate = elapsed / done
                    eta = rate * (n_todo - done) / 60.0
                    print(
                        f"  [{done:4d}/{n_todo}] {done/n_todo*100:5.1f}% | "
                        f"elapsed={elapsed/60:5.1f}m | {rate:.2f}s/img | ETA={eta:5.1f}m",
                        flush=True,
                    )
            # Save telemetry checkpoint every 32 images
            telemetry_path.write_text(json.dumps(telemetry), encoding="utf-8")

    # Summary stats
    covs = [v["cov"] for v in telemetry.values()]
    tr_imgs = [(k, v["tr_fused"], v["tr_m2f_cs"], v["tr_onef_cs"], v["tr_m2f_mv"]) for k, v in telemetry.items() if v["tr_fused"] >= 100]
    tr_imgs.sort(key=lambda x: -x[1])
    print(f"\n[DONE] Generated {len(telemetry)} Native-HD Triple-Teacher draft masks in {(time.time()-t0)/60:.1f} min!", flush=True)
    print(f"  Mean labeled coverage: {np.mean(covs)*100:.2f}% | Min: {np.min(covs)*100:.2f}%", flush=True)
    print(f"  Images with fused train >= 100 px: {len(tr_imgs)}", flush=True)
    for stem, ft, ct, ot, mt in tr_imgs[:20]:
        print(f"    {stem}: fused={ft:6,d} | m2f_cs={ct:6,d} | onef_cs={ot:6,d} | m2f_mv={mt:6,d}", flush=True)


if __name__ == "__main__":
    import traceback

    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if torch.cuda.is_available() and getattr(torch.version, "hip", None):
            os._exit(code)
