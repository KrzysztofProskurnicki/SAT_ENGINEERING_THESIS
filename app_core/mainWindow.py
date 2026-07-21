from __future__ import annotations

import sys
from pathlib import Path

from photoSlicer import slice_image, clear_dir
from modular.predict import predict_patches

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QImage
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QScrollArea,
)


# Color palette for each satellite class
CLASS_COLORS = {
    "AnnualCrop":           QColor(245, 189,  66, 140),   # warm yellow
    "Forest":               QColor( 34, 139,  34, 140),   # forest green
    "HerbaceousVegetation": QColor(124, 179,  66, 140),   # lime green
    "Highway":              QColor(158, 158, 158, 140),   # grey
    "Industrial":           QColor(183,  28,  28, 140),   # dark red
    "Pasture":              QColor(139, 195,  74, 140),   # light green
    "PermanentCrop":        QColor(255, 152,   0, 140),   # orange
    "Residential":          QColor(171, 71,  188, 140),   # purple
    "River":                QColor( 30, 136, 229, 140),   # blue
    "SeaLake":              QColor( 13,  71, 161, 140),   # deep blue
}

class MainWindow(QMainWindow):
    # main app window

    _STYLESHEET_PATH: Path = Path(__file__).parent / "style.qss"
    _UTILS_PATH: Path = Path(__file__).parent / "utils"
    _BASE_DIR: Path = Path(__file__).parent.parent
    _MODEL_PATH: Path = _BASE_DIR / "results" / "model_satelite.pth"
    _LABEL_MAP_PATH: Path = _BASE_DIR / "data" / "label_map.json"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Satellite Image Object Pointer")
        self.setGeometry(350, 170, 1000, 800)

        self._image_file_path: Path | None = None

        _app = QApplication.instance()
        self._screen_geometry = (
            _app.primaryScreen().availableGeometry() if _app else None
        )

        self._setup_ui()
        self._setup_events()
        self._load_stylesheet()

    # --- building UI ---

    def _setup_ui(self) -> None:
        self._scroll = QScrollArea()
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._scroll.setWidgetResizable(True)
        self.setCentralWidget(self._scroll)

        self._central_widget = QWidget()
        self._scroll.setWidget(self._central_widget)

        self._main_layout = QVBoxLayout(self._central_widget)

        self._build_top_bar()
        self._build_image_bar()
        self._build_button_bar()
        self._build_lower_bar()


    def _build_top_bar(self) -> None:
        self._top_bar = QWidget()
        self._top_bar.setObjectName("TopBar")

        title_layout = QHBoxLayout(self._top_bar)
        self._app_title = QLabel(
            "<span style='font-size:16px; font-weight:bold; color:#E2E8F0;'>"
            "Satellite Image Object Pointer</span><br/>"
            "<span style='font-size:12px; color:#64748B;'>"
            "Analyze&nbsp;&bull;&nbsp;Compare&nbsp;&bull;&nbsp;Annotate</span>"
        )
        title_layout.addWidget(self._app_title)

        self._main_layout.addWidget(self._top_bar)

    def _build_image_bar(self) -> None:
        self._image_bar = QWidget()
        self._image_bar.setObjectName("ImageBar")

        image_layout = QVBoxLayout(self._image_bar)
        image_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_layout.setSpacing(0)

        # shown before any image is loaded
        self._placeholder_icon = QLabel()
        self._placeholder_icon.setObjectName("PlaceholderIcon")
        self._placeholder_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        photo_pixmap = QPixmap(str(self._UTILS_PATH / "photo.png"))
        self._placeholder_icon.setPixmap(
            photo_pixmap.scaled(72, 72, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        )
        image_layout.addWidget(self._placeholder_icon)

        self._placeholder_title = QLabel("No image selected")
        self._placeholder_title.setObjectName("PlaceholderTitle")
        self._placeholder_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_layout.addWidget(self._placeholder_title)

        self._placeholder_sub = QLabel("Upload a satellite image to start analysis")
        self._placeholder_sub.setObjectName("PlaceholderSub")
        self._placeholder_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_layout.addWidget(self._placeholder_sub)

        # actual image goes here, hidden until user picks a file
        self._image_preview = QLabel()
        self._image_preview.setObjectName("ImagePreview")
        self._image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_preview.hide()
        image_layout.addWidget(self._image_preview)

        self._main_layout.addWidget(self._image_bar)

    def _build_button_bar(self) -> None:
        self._button_bar = QWidget()
        self._button_bar.setObjectName("ButtonBar")
        self._button_bar.setMaximumSize(screen_geometry.size())

        button_layout = QHBoxLayout(self._button_bar)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.addStretch()

        upload_icon = QIcon(str(self._UTILS_PATH / "upload.png"))
        self._btn_load = QPushButton(upload_icon, "  Upload Picture")
        self._btn_load.setObjectName("BtnLoad")
        self._btn_load.setIconSize(QSize(25, 25))
        button_layout.addWidget(self._btn_load)

        self._status_label = QLabel("Choose a file to upload")
        self._status_label.setObjectName("StatusLabel")
        button_layout.addWidget(self._status_label)

        self._btn_save = QPushButton("Save Picture")
        self._btn_save.setObjectName("BtnSave")
        button_layout.addWidget(self._btn_save)
        button_layout.addStretch()

        self._main_layout.addWidget(self._button_bar)

    def _build_lower_bar(self) -> None:
        self._lower_bar = QWidget()
        self._lower_bar.setObjectName("LowerBar")
        self._lower_bar.setMaximumSize(screen_geometry.size())

        lower_layout = QHBoxLayout(self._lower_bar)
        lower_layout.setSpacing(12)

        # Left column: color-only minimap
        self._left_column = QWidget()
        self._left_column.setObjectName("LeftColumn")
        self._left_column_layout = QVBoxLayout(self._left_column)
        self._left_column_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self._minimap_title = QLabel("MINIMAP")
        self._minimap_title.setObjectName("LegendTitle")
        self._left_column_layout.addWidget(self._minimap_title)

        self._minimap_label = QLabel()
        self._minimap_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._minimap_label.setStyleSheet("background-color: transparent;")
        self._left_column_layout.addWidget(self._minimap_label)

        # Right column: legend
        self._right_column = QWidget()
        self._right_column.setObjectName("RightColumn")
        self._right_column_layout = QVBoxLayout(self._right_column)
        self._right_column_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._right_column_layout.setContentsMargins(12, 12, 12, 12)

        self._legend_title = QLabel("LEGEND")
        self._legend_title.setObjectName("LegendTitle")
        self._right_column_layout.addWidget(self._legend_title)

        lower_layout.addWidget(self._left_column, stretch=1)
        lower_layout.addWidget(self._right_column, stretch=1)

        self._main_layout.addWidget(self._lower_bar)

    # --- events ---

    def _setup_events(self) -> None:
        self._btn_load.clicked.connect(self._load_image)
        self._btn_save.clicked.connect(self._save_image)

    # --- slots ---

    def _load_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )

        if not file_path:
            self._status_label.setText("No file selected.")
            return

        pixmap = QPixmap(file_path)
        if pixmap.isNull():
            self._status_label.setText("Error: could not load the selected file.")
            return

        clear_dir()
        self._image_file_path = Path(file_path)

        # swap placeholder for the real image
        self._placeholder_icon.hide()
        self._placeholder_title.hide()
        self._placeholder_sub.hide()
        self._image_preview.show()

        self._image_preview.setPixmap(pixmap)
        self._status_label.setText("Slicing image...")
        QApplication.processEvents()

        # Slice the image into 64x64 patches
        output_dir, grid_rows, grid_cols = slice_image(self._image_file_path)

        self._status_label.setText("Running predictions...")
        QApplication.processEvents()

        # Run model inference on all patches
        predictions = predict_patches(
            patches_dir=output_dir,
            model_path=str(self._MODEL_PATH),
            label_map_path=str(self._LABEL_MAP_PATH),
        )

        self._status_label.setText(
            f"Done — {len(predictions)} patches analyzed."
        )

        # Display colored overlay on the main image preview
        self._draw_overlay(pixmap, predictions, grid_rows, grid_cols)
        # Build color minimap in the left column
        self._draw_minimap(predictions, grid_rows, grid_cols)
        # Build legend in the right column
        self._build_legend(predictions)

    def _draw_overlay(self, original_pixmap: QPixmap, predictions: list[dict],
        grid_rows: int, grid_cols: int) -> None:
        overlay_pixmap = original_pixmap.copy()
        painter = QPainter(overlay_pixmap)

        patch_size = 64
        for pred in predictions:
            # Extract patch index from filename: "patch_0042.jpg" -> 42
            filename = pred["filename"]
            idx = int(filename.replace("patch_", "").replace(".jpg", ""))

            row = idx // grid_cols
            col = idx % grid_cols
            x = col * patch_size
            y = row * patch_size

            color = CLASS_COLORS.get(pred["predicted_class"], QColor(128, 128, 128, 100))
            painter.fillRect(x, y, patch_size, patch_size, color)

        painter.end()

        # Replace the original image with the overlay
        self._image_preview.setPixmap(overlay_pixmap)

    def _draw_minimap(self, predictions: list[dict],
                      grid_rows: int, grid_cols: int) -> None:
        pixel_size = 5
        img_w = grid_cols * pixel_size
        img_h = grid_rows * pixel_size

        minimap_image = QImage(img_w, img_h, QImage.Format.Format_RGB32)
        minimap_image.fill(QColor(17, 24, 39))  # match #111827 background

        painter = QPainter(minimap_image)

        for pred in predictions:
            filename = pred["filename"]
            idx = int(filename.replace("patch_", "").replace(".jpg", ""))

            row = idx // grid_cols
            col = idx % grid_cols
            x = col * pixel_size
            y = row * pixel_size

            color = CLASS_COLORS.get(pred["predicted_class"], QColor(128, 128, 128))
            # Use fully opaque color for the minimap
            solid_color = QColor(color.red(), color.green(), color.blue(), 255)
            painter.fillRect(x, y, pixel_size, pixel_size, solid_color)

        painter.end()

        # Scale up with nearest-neighbor to keep crisp pixel look
        minimap_pixmap = QPixmap.fromImage(minimap_image)
        scaled = minimap_pixmap.scaled(
            img_w * 3, img_h * 3,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._minimap_label.setPixmap(scaled)

    def _build_legend(self, predictions: list[dict]) -> None:
        while self._right_column_layout.count() > 1:
            item = self._right_column_layout.takeAt(1)
            if item.widget():
                item.widget().deleteLater()

        self._right_column_layout.setSpacing(10)

        # Count occurrences of each class
        class_counts: dict[str, int] = {}
        for pred in predictions:
            cls = pred["predicted_class"]
            class_counts[cls] = class_counts.get(cls, 0) + 1

        total = len(predictions) if predictions else 1

        # Sort by count descending
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)

        for class_name, count in sorted_classes:
            percentage = (count / total) * 100
            color = CLASS_COLORS.get(class_name, QColor(128, 128, 128))

            entry = QWidget()
            entry.setStyleSheet("background-color: transparent;")
            entry_layout = QHBoxLayout(entry)
            entry_layout.setContentsMargins(12, 6, 12, 6)

            # Color swatch
            swatch = QLabel("")
            swatch.setFixedSize(16, 16)
            swatch.setStyleSheet(
                f"background-color: rgba({color.red()}, {color.green()}, {color.blue()}, 255);"
                f"border-radius: 3px; border: none; min-width: 16px; min-height: 16px;"
            )
            entry_layout.addWidget(swatch)

            # Class name and percentage
            text = QLabel(f"  {class_name}  —  {percentage:.1f}%  ({count})")
            text.setMinimumWidth(180)
            text.setStyleSheet(
                "color: #CBD5E1; font-size: 13px; background-color: transparent;"
                "border: none; padding-left: 4px;"
            )
            entry_layout.addWidget(text)
            entry_layout.addStretch()

            self._right_column_layout.addWidget(entry)

        self._right_column_layout.addStretch()

    def _save_image(self) -> None:
        # TODO: implement saving
        raise NotImplementedError("Save functionality is not yet implemented.")

    def closeEvent(self, event) -> None:
        clear_dir()
        event.accept()

    # --- stylesheet ---

    def _load_stylesheet(self) -> None:
        try:
            qss = self._STYLESHEET_PATH.read_text(encoding="utf-8")
            self.setStyleSheet(qss)
        except FileNotFoundError:
            print(f"[Warning] Stylesheet not found: {self._STYLESHEET_PATH}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    screen = app.primaryScreen()
    screen_geometry = screen.availableGeometry()
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
