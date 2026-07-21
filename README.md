# Satellite Image Classification & Analysis Tool (Engineering Thesis)

This project is an engineering thesis focused on the classification and analysis of satellite imagery using Deep Learning. It features a custom Convolutional Neural Network (CNN) built in PyTorch to classify satellite images into 10 distinct land cover categories. The project also provides a modern graphical user interface (GUI) built with PySide6, allowing users to upload large satellite images, slice them into patches, and visualize the model's predictions with an interactive color-coded overlay.

#MODEL CAN ONLY PREDICT FROM EUROSAT II IMAGES#
#The upcoming update will provide predictions based on Google Earth screenshots#

## Key Features

* **Deep Learning Model (PyTorch):** A custom CNN architecture (`SatelliteCNN`) with 4 convolutional blocks designed for efficient and accurate image classification.
* **10 Land Cover Classes:** Capable of predicting the following classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, and SeaLake.
* **Desktop GUI Application (PySide6):** A sleek, responsive desktop application for analyzing large satellite images.
* **Automated Image Slicing:** Automatically divides large input images into smaller 64x64 patches for localized model inference.
* **Visual Overlays & Minimap:** Renders color-coded overlays on the original image corresponding to predicted classes, along with a minimap and a statistical legend.
* **Robust Training Pipeline:** Comprehensive training script with support for learning rate scheduling (`ReduceLROnPlateau`), early stopping, and performance tracking (accuracy, loss, confusion matrix generation).

## Project Structure

```text
SAT_ENGINEERING_THESIS/
│
├── app_core/                   # GUI Application Module
│   ├── mainWindow.py           # Main PySide6 window and UI logic
│   ├── photoSlicer.py          # Utilities for slicing large images into patches
│   ├── style.qss               # Stylesheet for the GUI
│   └── utils/                  # UI assets (icons, placeholders, etc.)
│
├── modular/                    # Deep Learning Model & Training Module
│   ├── main.py                 # Main training script (data setup, model training, evaluation)
│   ├── model_builder.py        # PyTorch definition of the SatelliteCNN architecture
│   ├── data_setup.py           # Data loaders and dataset preparation
│   ├── engine.py               # Core training and testing loops
│   ├── predict.py              # Inference logic for the GUI application
│   └── utils.py                # Helper functions for plots, confusion matrices, etc.
│
├── data/                       # Directory for dataset
│   └── label_map.json          # Mapping of class indices to names
│
├── results/                    # Output directory for saved models and plots
│   ├── model_satelite.pth      # Best saved model weights
│   └── *.png / *.json          # Confusion matrices, prediction samples, and learning history
│
├── train.csv                   # Training dataset metadata
├── validation.csv              # Validation dataset metadata
└── test.csv                    # Test dataset metadata
```

## Requirements

The project uses Python and relies on the following key libraries:
* `torch` / `torchvision` (PyTorch for deep learning)
* `PySide6` (For the GUI application)
* `Pillow` (For image processing)
* `matplotlib` (For generating training plots and confusion matrices)
* `pandas` / `numpy` (For data manipulation)

## Usage

### 1. Training the Model
To train the model from scratch, run the `main.py` script inside the `modular` folder from the project root:
```bash
python modular/main.py
```
This script will:
- Load the dataset using the CSV files (`train.csv`, `validation.csv`, `test.csv`).
- Train the `SatelliteCNN` model.
- Generate performance graphs, a confusion matrix, and save the best model weights (`model_satelite.pth`) into the `results/` directory.

### 2. Running the GUI Application
To launch the "Satellite Image Object Pointer" application, run:
```bash
python app_core/mainWindow.py
```
1. Click **Upload Picture** to select a large satellite image.
2. The application will slice the image and run the pre-trained model on each patch.
3. A color-coded overlay will be displayed over the image, showing the predicted land cover types along with a summary legend and a minimap.

## Author
Krzysztof Proskurnicki
