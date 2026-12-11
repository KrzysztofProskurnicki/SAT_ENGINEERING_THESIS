# Satellite Image Classification & Analysis Tool

This engineering thesis project classifies land cover in RGB satellite imagery using a four-block PyTorch convolutional network trained on EuroSAT. The desktop application, **Satellite Image Object Pointer**, assigns one of ten classes to each complete 64 × 64 pixel patch.

## Use the Windows application

Double-click `dist/SatelliteClassifier.exe` if you have the Windows x64 build. The executable includes Python, the trained model and its class map. To use it on another Windows x64 computer, copy the single file. Startup can take a moment while it extracts its libraries.

1. Click **Upload Picture** and select a PNG, JPEG, BMP or TIFF image at least 64 pixels wide and high. The application processes non-overlapping patches. Partial patches along the right or bottom edge keep their original pixels.
2. Use the coloured overlay and minimap to locate predicted classes. The legend shows each class's patch count and share of all classified patches. Hover over a patch to see its class and prediction confidence.
3. Click **Save Picture** to export the overlay as a PNG. The exported image displays the confidence rounded to a whole percentage inside each classified patch.

## Run from source

The commands below use PowerShell in the project root. The project was tested with 64-bit Python 3.11 on Windows. The application and training script use CUDA when available through PyTorch and otherwise run on the CPU.

For a new checkout, use a Python 3.11 interpreter to create the virtual environment. If the project already has a working `.venv`, skip the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The GUI reads two files relative to the project root. Place the trained `SatelliteCNN` weights in `results/model_satelite.pth`, or generate them with the training command below. Place the matching class map in `data/label_map.json`. For the supplied EuroSAT split, the file contains the following mapping.

```json
{
  "AnnualCrop": 0,
  "Forest": 1,
  "HerbaceousVegetation": 2,
  "Highway": 3,
  "Industrial": 4,
  "Pasture": 5,
  "PermanentCrop": 6,
  "Residential": 7,
  "River": 8,
  "SeaLake": 9
}
```

Make the project root available to Python so the GUI can import `model_training.predict`, then launch the application.

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe app_core\mainWindow.py
```

## Train and evaluate the model

Place the EuroSAT RGB images under `data/` in their class folders, for example `data/Forest/Forest_1.jpg`. The loader reads the relative image path from `Filename` and the integer class index from `Label`. The supplied splits contain 18,900 training images (`train.csv`), 5,400 validation images (`validation.csv`) and 2,700 test images (`test.csv`).

```powershell
.\.venv\Scripts\python.exe model_training\main.py
```

Training applies random quarter-turn rotations and horizontal and vertical flips to the training images. The default configuration uses Adam, an initial learning rate of 0.001, a batch size of 32 and up to 100 epochs. The scheduler reduces the learning rate when validation loss plateaus. Early stopping uses a patience of 12 epochs.

The script saves the weights with the lowest validation loss and reloads them for the final test. Each run writes the following files to `results/`, replacing earlier files with the same names.

| File | Contents |
| --- | --- |
| `model_satelite.pth` | Best weights used by the desktop application |
| `wyniki_mojego_modelu.json` | Training and validation history plus test loss, accuracy, macro precision, macro recall and macro F1 |
| `wykres_finalny.png` | Training and validation accuracy and loss by epoch |
| `confusion_matrix.png` | Test confusion matrix with percentages within each true class |
| `sample_predictions.png` | Sample test images with their true and predicted classes |

## Build the Windows executable

Use the same Windows x64 environment and model files as for the source application. Install PyInstaller for this step and build from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install PyInstaller==6.21.0
.\.venv\Scripts\python.exe -m PyInstaller SatelliteClassifier.spec
```

The build produces `dist/SatelliteClassifier.exe` with the weights, class map, Qt stylesheet and icons bundled inside. A CUDA-enabled PyTorch build includes the CUDA libraries and produces a larger file. Rebuild the executable after changing the model you want to distribute.

## Source layout

| Path | Purpose |
| --- | --- |
| `app_core/` | PySide6 window, image slicing, stylesheet and icons |
| `model_training/model_builder.py` | Definition of the four-block `SatelliteCNN` with global average pooling |
| `model_training/main.py` | Training entry point. Uses `data_setup.py` to load images and `engine.py` for training, validation and testing |
| `model_training/predict.py` | GUI inference. Loads patches through `inference_dataset.py` and returns the predicted class and confidence for each patch |
| `model_training/utils.py` | Early stopping, training history and evaluation plots |
| `SatelliteClassifier.spec` | PyInstaller configuration for the single-file build |

## Author

Krzysztof Proskurnicki
