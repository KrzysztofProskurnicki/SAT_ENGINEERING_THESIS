from __future__ import annotations

from pathlib import Path

from PIL import Image

from mainWindow import MainWindow


class PhotoSlicer:
    """Reads the currently-loaded image path from MainWindow and slices it."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window


    def slice(self):
        print("essa")
        file_path: Path | None = self._window.image_file_path
        if file_path is None:
            raise ValueError("No image has been loaded yet.")

        image = Image.open(file_path)
        print(image.size)
        return True
