import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ensure_package(import_name, pip_name):
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing {pip_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


ensure_package("PIL", "pillow")
ensure_package("cv2", "opencv-python-headless")

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = SCRIPT_DIR / "assets" / "images"
MANIFEST_PATH = Path(r"D:\AntiGravity\Temp\qua-tang-nhu-ori\image_manifest.json")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def enhance_single_image(img_path: Path):
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        orig_w, orig_h = im.size

    rgb = np.array(im, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. Gentle color denoising (removes old-photo grain while preserving natural skin)
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Mild local contrast balance (CLAHE on L channel, blended 65/35 to clear haze gently)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_blend = cv2.addWeighted(l_clahe, 0.65, l_chan, 0.35, 0)
    lab_enhanced = cv2.merge((l_blend, a_chan, b_chan))
    bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 3. Upscale 2x using Lanczos + soft edge smoothing if width < 1000px
    upscaled_2x = False
    if orig_w < 1000:
        upscaled_2x = True
        pil_tmp = Image.fromarray(cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB))
        pil_up = pil_tmp.resize((orig_w * 2, orig_h * 2), Image.Resampling.LANCZOS)
        bgr_up = cv2.cvtColor(np.array(pil_up, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        # Gentle edge-preserving smoothing blended 25% to suppress jaggedness
        smooth = cv2.bilateralFilter(bgr_up, d=5, sigmaColor=22, sigmaSpace=22)
        bgr_out = cv2.addWeighted(smooth, 0.25, bgr_up, 0.75, 0)
        pil_work = Image.fromarray(cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB))
    else:
        pil_work = Image.fromarray(cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB))

    # 4. Balanced Unsharp Mask for natural facial clarity and fabric edges
    pil_sharp = pil_work.filter(ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=4))

    final_w, final_h = pil_sharp.size
    out_path = img_path.with_suffix(".jpg")
    pil_sharp.save(out_path, format="JPEG", quality=92, optimize=True, progressive=True, subsampling=0)
    if out_path != img_path and img_path.exists():
        img_path.unlink()

    sub_hd_art_frame = orig_w < 1200 and max(orig_w, orig_h) < 1280
    return {
        "filename": out_path.name,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "final_width": final_w,
        "final_height": final_h,
        "upscaled_2x": upscaled_2x,
        "sub_hd_art_frame": sub_hd_art_frame,
        "size_bytes": out_path.stat().st_size,
    }


def main():
    if not IMAGES_DIR.exists():
        print(f"ERROR: Images directory not found: {IMAGES_DIR}")
        sys.exit(1)

    files = sorted(
        [f for f in IMAGES_DIR.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS],
        key=lambda p: p.name,
    )
    if not files:
        print(f"No images found in {IMAGES_DIR}")
        sys.exit(1)

    print(f"Enhancing {len(files)} images in {IMAGES_DIR} ...")
    manifest = []
    for f in files:
        info = enhance_single_image(f)
        manifest.append(info)
        tag = "2x LANCZOS" if info["upscaled_2x"] else "1x"
        frame = "ART-FRAME" if info["sub_hd_art_frame"] else "HD-WIDE"
        print(
            f"  {info['filename']:<16} {info['orig_width']:>4}x{info['orig_height']:<4} -> "
            f"{info['final_width']:>4}x{info['final_height']:<4} [{tag:<10}] [{frame:<9}] "
            f"{info['size_bytes']//1024:>4} KB"
        )

    if MANIFEST_PATH.parent.exists():
        MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Manifest saved: {MANIFEST_PATH}")

    print("Image enhancement complete.")


if __name__ == "__main__":
    main()
