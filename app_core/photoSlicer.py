from pathlib import Path
import numpy as np
import cv2
import os
from numpy.lib.stride_tricks import as_strided
from concurrent.futures import ThreadPoolExecutor

def get_patches_vectorized(image, window_size, step_size):
    win_h, win_w = window_size
    step_h = step_w = step_size
    h, w, c = image.shape

    grid_h = (h- win_h) // step_h + 1
    grid_w = (w- win_w) // step_w + 1

    stride_h, stride_w, stride_c = image.strides
    new_shape = (grid_h, grid_w, win_h, win_w, c)
    new_strides = (stride_h * step_h, stride_w * step_w, stride_h, stride_w, stride_c)

    patches_view = as_strided(image, shape=new_shape, strides=new_strides)
    return patches_view.reshape(-1, win_h, win_w, c), grid_h, grid_w

def save_single_patch(args):
    filepath, patch = args
    cv2.imwrite(filepath, np.ascontiguousarray(patch))

def clear_dir(dir_name: str = "mini_pictures") -> None:
    mini_pictures_dir = Path(__file__).parent / "mini_pictures"
    if mini_pictures_dir.exists():
        for file_p in mini_pictures_dir.glob("*"):
            if file_p.is_file():
                try:
                    file_p.unlink()
                except Exception as e:
                    print(f"[Warning] Failed to delete {file_p}: {e}")
        return print("[INFO] Cleaned up mini_pictures directory.")
    return print("[INFO] Does not exists.")

def slice_image(file_path: Path) -> tuple[str, int, int]:
    clear_dir()
    image = cv2.imread(str(file_path))
    window_size = (64, 64)
    step_size = 64
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini_pictures")

    os.makedirs(output_dir, exist_ok=True)

    patches, grid_h, grid_w = get_patches_vectorized(image, window_size, step_size)
    total_patches = patches.shape[0]
    tasks = []

    for i in range(total_patches):
        filepath = os.path.join(output_dir, f"patch_{i:04d}.jpg")
        tasks.append((filepath, patches[i]))

    with ThreadPoolExecutor(max_workers=12) as executor:
        executor.map(save_single_patch, tasks)

    return output_dir, grid_h, grid_w
