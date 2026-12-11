from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageMath, ImageOps

OUTPUT_DIR = Path(__file__).resolve().parent / "mini_pictures"
PATCH_SIZE = 64


def clear_dir(dir_name: str = "mini_pictures") -> None:
    if OUTPUT_DIR.exists():
        for file_p in OUTPUT_DIR.glob("*"):
            if file_p.is_file():
                try:
                    file_p.unlink()
                except Exception as e:
                    print(f"[Warning] Failed to delete {file_p}: {e}")
        return print("[INFO] Cleaned up mini_pictures directory.")
    return print("[INFO] Does not exists.")


def _as_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode.startswith("I;16"):
        # Keep the high byte of each 16-bit pixel before conversion to RGB.
        image = image.convert("I").point(lambda value: value / 256)
    elif image.format == "TIFF" and image.mode == "RGBA":
        return Image.merge("RGB", image.convert("RGBa").split()[:3])
    elif image.format == "JPEG" and image.mode == "CMYK":
        # Match the integer CMYK conversion used for existing JPEG inputs.
        cyan, magenta, yellow, black = image.split()
        light = ImageOps.invert(black)
        channels = [
            ImageMath.lambda_eval(lambda v: v["light"] - ((v["ink"] * v["light"]) >> 8),
                                  ink=ink, light=light).convert("L")
            for ink in (cyan, magenta, yellow)
        ]
        return Image.merge("RGB", channels)
    return image.convert("RGB")


def slice_image(file_path: Path) -> tuple[str, int, int]:
    clear_dir()
    OUTPUT_DIR.mkdir(exist_ok=True)
    with Image.open(file_path) as source:
        ImageOps.exif_transpose(source, in_place=True)
        image = _as_rgb(source)
        rows, cols = image.height // PATCH_SIZE, image.width // PATCH_SIZE

        def save_row(row):
            top = row * PATCH_SIZE
            for col in range(cols):
                left = col * PATCH_SIZE
                patch = image.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
                patch.save(OUTPUT_DIR / f"patch_{row * cols + col:04d}.png")

        with ThreadPoolExecutor(max_workers=12) as executor:
            list(executor.map(save_row, range(rows)))
    return str(OUTPUT_DIR), rows, cols
