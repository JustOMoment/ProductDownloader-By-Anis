import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageOps


def is_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _determine_target_size(width: int, height: int) -> int:
    if width >= 1500 or height >= 1500:
        return 2000
    return 1000


def _flatten_to_white_rgb(src_path: Path, temp_png: Path) -> tuple[int, int]:
    """
    Corectează orientarea EXIF, transformă orice transparență în ALB pur (#FFFFFF)
    și salvează un PNG temporar pregătit pentru redimensionare cu padding alb.
    """
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        width, height = img.size

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[3])
            rgb_img = background
        else:
            rgb_img = img.convert("RGB")

        rgb_img.save(temp_png, format="PNG")
        return width, height


def _process_with_ffmpeg(input_path: Path, output_path: Path, target_size: int) -> bool:
    """Păstrează proporțiile originale și completează restul cu fundal ALB pur via FFmpeg."""
    vf_filter = (
        f"scale={target_size}:{target_size}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={target_size}:{target_size}:(ow-iw)/2:(oh-ih)/2:color=white"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        vf_filter,
        "-q:v",
        "2",
        str(output_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return result.returncode == 0 and output_path.exists()
    except Exception:
        return False


def _process_with_pillow(input_path: Path, output_path: Path, target_size: int) -> bool:
    """Fallback cu Pillow: păstrează proporțiile și centrează pe canvas ALB pur."""
    try:
        with Image.open(input_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
            offset_x = (target_size - rgb.width) // 2
            offset_y = (target_size - rgb.height) // 2
            canvas.paste(rgb, (offset_x, offset_y))
            canvas.save(output_path, format="JPEG", quality=95, optimize=True)
        return True
    except Exception:
        return False


def process_image(
    src_path: Path,
    dir_1000: Path,
    dir_2000: Path,
    use_ffmpeg: bool = True,
) -> tuple[bool, Path | None, dict]:
    dir_1000.mkdir(parents=True, exist_ok=True)
    dir_2000.mkdir(parents=True, exist_ok=True)

    temp_png = src_path.with_suffix(".tmp_clean.png")
    report_entry = {
        "file": src_path.name,
        "original_resolution": "N/A",
        "target_resolution": "N/A",
        "final_resolution": "N/A",
        "format": "JPG",
        "padding_applied": "YES (white #FFFFFF, aspect ratio kept)",
    }

    try:
        orig_w, orig_h = _flatten_to_white_rgb(src_path, temp_png)
        target_size = _determine_target_size(orig_w, orig_h)
        out_dir = dir_2000 if target_size == 2000 else dir_1000
        output_path = out_dir / f"{src_path.stem}_{target_size}x{target_size}.jpg"

        report_entry["original_resolution"] = f"{orig_w}x{orig_h}"
        report_entry["target_resolution"] = f"{target_size}x{target_size}"

        success = False
        if use_ffmpeg and is_ffmpeg_available():
            success = _process_with_ffmpeg(temp_png, output_path, target_size)

        if not success:
            success = _process_with_pillow(temp_png, output_path, target_size)

        if success and output_path.exists():
            with Image.open(output_path) as out_img:
                report_entry["final_resolution"] = f"{out_img.size[0]}x{out_img.size[1]}"

        return success, (output_path if success else None), report_entry
    except Exception as exc:
        print(f"[EROARE] Nu s-a putut procesa {src_path.name}: {exc}")
        return False, None, report_entry
    finally:
        if temp_png.exists():
            try:
                temp_png.unlink()
            except Exception:
                pass


def process_batch(image_paths: list[Path], output_product_dir: str | Path) -> dict:
    base = Path(output_product_dir)
    dir_1000 = base / "Images_1000x1000"
    dir_2000 = base / "Images_2000x2000"
    use_ffmpeg = is_ffmpeg_available()

    if not use_ffmpeg:
        print("[AVERTISMENT] FFmpeg nu a fost găsit în PATH. Se folosește Pillow ca fallback.")

    results = {
        "total": len(image_paths),
        "converted": 0,
        "count_1000": 0,
        "count_2000": 0,
        "failed": 0,
        "outputs": [],
        "details": [],
    }

    for img_path in image_paths:
        ok, out_path, entry = process_image(img_path, dir_1000, dir_2000, use_ffmpeg=use_ffmpeg)
        results["details"].append(entry)
        if ok and out_path:
            results["converted"] += 1
            results["outputs"].append(out_path)
            if entry["target_resolution"] == "2000x2000":
                results["count_2000"] += 1
            else:
                results["count_1000"] += 1
        else:
            results["failed"] += 1

    return results