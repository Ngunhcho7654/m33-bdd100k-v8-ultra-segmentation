"""One-command downloader for M33 v8 Ultra trained checkpoints from GitHub Releases."""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_REPO = "Ngunhcho7654/m33-bdd100k-v8-ultra-segmentation"
DEFAULT_TAG = "v8-ultra-weights"

# Exact 9 member checkpoints of the flagship v8 Ultra 5-Family Ensemble (70.26% mIoU)
CHECKPOINT_ASSETS = {
    "v8_eomt_large_1024": ("student-v8-eomt-large-1024", "student-v8-eomt-large-1024.zip"),
    "v8_eomt_dinov3_large": ("student-v8-eomt-dinov3-large", "student-v8-eomt-dinov3-large.zip"),
    "v8_dinov2_large": ("student-v8-dinov2-large-hd", "student-v8-dinov2-large-hd.zip"),
    "v8_segformer_b5": ("student-v8-segformer-b5-hd", "student-v8-segformer-b5-hd.zip"),
    "v8_convnext_large": ("student-v8-convnext-large-hd", "student-v8-convnext-large-hd.zip"),
    "v6_segformer_b5": ("student-v6-segformer-b5-hd", "student-v6-segformer-b5-hd.zip"),
    "v6_convnext_large": ("student-v6-convnext-large-hd", "student-v6-convnext-large-hd.zip"),
    "v6_dinov2_large": ("student-v6-dinov2-large-hd", "student-v6-dinov2-large-hd.zip"),
    "v7_dinov2_large": ("student-v7-dinov2-large-hd", "student-v7-dinov2-large-hd.zip"),
}

PRESETS = {
    # Fast ~1.5 GB showcase preset: strongest single model (EoMT-1024 69.18%) + fastest Video/ONNX model (SegFormer-B5)
    "flagship": ["v8_eomt_large_1024", "v8_segformer_b5"],
    # Full 9-model v8 Ultra 5-Family Ensemble (70.26% mIoU TTA / 70.01% Single-Pass)
    "ultra": list(CHECKPOINT_ASSETS.keys()),
}


def _target_dir(study_name: str) -> Path:
    return ROOT / "checkpoints" / "studies" / study_name / "pilot_student" / "best"


def _is_installed(study_name: str) -> bool:
    d = _target_dir(study_name)
    return (d / "config.json").is_file() and (d / "model.safetensors").is_file()


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[DOWNLOAD] {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "M33-v8-Ultra-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_sz = 1024 * 1024
        while True:
            buf = resp.read(chunk_sz)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = 100.0 * done / total
                print(
                    f"\r  -> {done / (1024**2):7.1f} / {total / (1024**2):7.1f} MB ({pct:5.1f}%)",
                    end="",
                    flush=True,
                )
        print("", flush=True)
    tmp.replace(dst)


def download_and_extract(model_keys: list[str], repo: str, tag: str, *, force: bool = False) -> int:
    cache_zips = ROOT / "checkpoints" / ".release_zips"
    cache_zips.mkdir(parents=True, exist_ok=True)
    failed = 0

    for key in model_keys:
        if key not in CHECKPOINT_ASSETS:
            print(f"[WARN] Unknown model key: {key}", flush=True)
            failed += 1
            continue
        study_name, zip_name = CHECKPOINT_ASSETS[key]
        if not force and _is_installed(study_name):
            print(f"[OK] Đã có sẵn: {key} -> {_target_dir(study_name)}", flush=True)
            continue

        url = f"https://github.com/{repo}/releases/download/{tag}/{zip_name}"
        zip_path = cache_zips / zip_name
        try:
            _download_file(url, zip_path)
            print(f"[EXTRACT] Giải nén {zip_name} -> {ROOT / 'checkpoints' / 'studies' / study_name}...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(ROOT)
            zip_path.unlink(missing_ok=True)
            if _is_installed(study_name):
                print(f"[DONE] Sẵn sàng: {key}!", flush=True)
            else:
                print(f"[ERR] Giải nén xong nhưng không thấy model.safetensors tại {_target_dir(study_name)}", flush=True)
                failed += 1
        except Exception as exc:
            print(f"[ERR] Tải thất bại {key} ({url}): {exc}", flush=True)
            failed += 1
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description="Tải trọng số M33 v8 Ultra từ GitHub Releases")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="flagship", help="flagship (~1.5GB, 69.18% 1M) hoặc ultra (~9GB, 70.26% 9M)")
    ap.add_argument("--models", nargs="*", default=None, help="Chỉ tải các model key cụ thể")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo owner/name")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="GitHub release tag")
    ap.add_argument("--force", action="store_true", help="Tải lại kể cả khi đã có sẵn")
    ap.add_argument("--list", action="store_true", help="Liệt kê trạng thái các checkpoint trên máy")
    args = ap.parse_args()

    if args.list:
        for k, (study, zname) in CHECKPOINT_ASSETS.items():
            st = "✅ Đã có" if _is_installed(study) else "⏳ Chưa tải"
            print(f"  {k:<22} | {st:<12} | {zname}")
        return 0

    keys = args.models if args.models else PRESETS[args.preset]
    print(f"=== M33 v8 Ultra Weight Downloader ({args.repo} @ {args.tag}) ===", flush=True)
    print(f"Mục tiêu ({len(keys)} checkpoint): {', '.join(keys)}", flush=True)
    failed = download_and_extract(keys, args.repo, args.tag, force=args.force)
    if failed:
        print(f"\n[WARN] Có {failed} checkpoint chưa tải được. Kiểm tra kết nối mạng hoặc Release tag '{args.tag}'.", flush=True)
        return 1
    print("\n[SUCCESS] Đã tải & cài đặt thành công toàn bộ trọng số yêu cầu!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
