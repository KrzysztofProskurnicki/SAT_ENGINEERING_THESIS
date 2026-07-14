from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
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
import sys


class MainWindow(QMainWindow):
    # main app window

    _STYLESHEET_PATH: Path = Path(__file__).parent / "style.qss"
    _UTILS_PATH: Path = Path(__file__).parent / "utils"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Satellite Image Object Pointer")
        self.setGeometry(350, 170, 1000, 800)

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

        self._left_column = QWidget()
        self._left_column.setObjectName("LeftColumn")
        self._left_column_layout = QVBoxLayout(self._left_column)

        self._right_column = QWidget()
        self._right_column.setObjectName("RightColumn")
        self._right_column_layout = QVBoxLayout(self._right_column)

        self._legend_title = QLabel("LEGEND")
        self._legend_title.setObjectName("LegendTitle")
        self._right_column_layout.setAlignment(Qt.AlignmentFlag.AlignCenter.AlignTop)
        self._right_column_layout.addWidget(self._legend_title)

        lower_layout.addWidget(self._left_column)
        lower_layout.addWidget(self._right_column)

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

        # swap placeholder for the real image
        self._placeholder_icon.hide()
        self._placeholder_title.hide()
        self._placeholder_sub.hide()
        self._image_preview.show()

        self._image_preview.setPixmap(pixmap)
        self._status_label.setText("Picture uploaded successfully.")

    def _save_image(self) -> None:
        # TODO: implement saving
        raise NotImplementedError("Save functionality is not yet implemented.")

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
