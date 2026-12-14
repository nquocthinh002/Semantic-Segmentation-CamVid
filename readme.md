# Semantic Segmentation – CamVid

A semantic segmentation project built with **PyTorch and U-Net**, trained on the CamVid dataset to perform pixel-level scene understanding.

## ✨ Features

- U-Net architecture implemented with PyTorch.
- Pixel-level classification of road scene images.
- 11 semantic classes.
- RGB mask preprocessing and label encoding.
- Training and validation pipeline.
- Evaluation using Pixel Accuracy, Mean IoU and Dice Score.
- Segmentation mask visualization and overlay.

## 🏷️ Classes

Sky · Building · Pole · Road · Pavement · Tree · SignSymbol · Fence · Car · Pedestrian · Bicyclist

## 🛠️ Tech Stack

- Python
- PyTorch
- U-Net
- NumPy
- Matplotlib
- Pillow
- TensorBoard

## 📂 Project Structure

```text
Semantic-Segmentation-CamVid/
├── checkpoints/
│   ├── best_model.pt
│   └── last_model.pt
├── outputs/
├── camvid_classses.py
├── dataset.py
├── model.py
├── metrics.py
├── train.py
├── inference.py
└── requirements.txt
```

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/nquocthinh002/Semantic-Segmentation-CamVid.git

cd Semantic-Segmentation-CamVid
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Prepare CamVid dataset**

Expected dataset structure:

```text
CamVid/
├── train/
├── train_labels/
├── val/
├── val_labels/
├── test/
└── test_labels/
```

**4. Configure dataset path**

Update the dataset root path in `train.py` and `inference.py` to your local CamVid directory.

**5. Train the model**

```bash
python train.py
```

**6. Run inference**

Make sure the trained checkpoint is available in `./checkpoints/best_model.pt`, then run:

```bash
python inference.py
```

## 📊 Evaluation Metrics

- **Pixel Accuracy** – Percentage of correctly classified pixels.
- **Mean IoU** – Average Intersection over Union across classes.
- **Dice Score** – Measures overlap between predictions and ground-truth masks.

## 👨‍💻 Author

[GitHub](https://github.com/nquocthinh002)