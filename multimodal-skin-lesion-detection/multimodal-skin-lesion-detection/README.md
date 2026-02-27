# 🔬 Multi-Modal Network: Skin Lesion Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning framework for **multi-modal skin lesion classification** using a novel Two-Channel architecture combining **ResNet152** and **InceptionV3**. This project achieves a **mean AUC of 91.68%**, outperforming single-channel baselines by **15%**.

<p align="center">
  <img src="assets/architecture.png" alt="Two-Channel Architecture" width="700"/>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Results](#results)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Experiments](#experiments)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Skin cancer is one of the most common cancers worldwide. Early and accurate detection of skin lesions is critical for effective treatment. This project implements a **multi-modal Two-Channel deep learning model** that fuses features from two state-of-the-art architectures to classify different types of skin lesions.

### Key Achievements

| Metric | Value |
|--------|-------|
| **Mean AUC** | 91.68% |
| **Improvement over baseline** | +15% |
| **Processing time reduction** | 30% (via optimized datasets) |
| **Architecture** | Two-Channel (ResNet152 + InceptionV3) |

### Lesion Categories

The model classifies the following skin lesion types (based on the ISIC dataset):

- **MEL** — Melanoma
- **NV** — Melanocytic Nevus
- **BCC** — Basal Cell Carcinoma
- **AKIEC** — Actinic Keratosis / Intraepithelial Carcinoma
- **BKL** — Benign Keratosis
- **DF** — Dermatofibroma
- **VASC** — Vascular Lesion

---

## Architecture

### Two-Channel Model

The Two-Channel model fuses feature representations from two pre-trained networks:

```
┌─────────────────┐     ┌─────────────────┐
│   Channel A:    │     │   Channel B:    │
│   ResNet152     │     │  InceptionV3    │
│  (224×224 input)│     │ (299×299 input) │
└────────┬────────┘     └────────┬────────┘
         │                       │
    Feature Map              Feature Map
    (2048-d)                 (2048-d)
         │                       │
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │   Feature   │
              │   Fusion    │
              │  (Concat)   │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  FC Layer   │
              │  (4096-d)   │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Dropout    │
              │  (0.5)      │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  FC Layer   │
              │  (7 classes) │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Softmax    │
              └─────────────┘
```

### Single-Channel Baselines

- **ResNet152**: Deep residual network with 152 layers, pre-trained on ImageNet
- **InceptionV3**: Google's inception architecture with factorized convolutions

---

## Results

### Model Comparison

| Model | AUC (%) | Accuracy (%) | F1-Score |
|-------|---------|-------------|----------|
| ResNet152 (baseline) | 79.84 | 76.2 | 0.74 |
| InceptionV3 (baseline) | 81.12 | 78.5 | 0.77 |
| **Two-Channel (Ours)** | **91.68** | **88.3** | **0.87** |

### Per-Class AUC

| Class | ResNet152 | InceptionV3 | Two-Channel |
|-------|-----------|-------------|-------------|
| MEL | 78.2 | 80.1 | 90.5 |
| NV | 85.3 | 86.7 | 94.2 |
| BCC | 80.1 | 82.4 | 92.8 |
| AKIEC | 75.6 | 77.3 | 88.4 |
| BKL | 79.4 | 81.0 | 91.3 |
| DF | 82.7 | 83.5 | 93.1 |
| VASC | 77.5 | 76.8 | 91.5 |

### Training Curves

The Two-Channel model converges faster and achieves higher validation AUC compared to single-channel models.

---

## Dataset

This project uses the [ISIC 2018 Skin Lesion Analysis Dataset](https://challenge.isic-archive.com/landing/2018/).

### Dataset Preparation

We created **optimized smaller datasets** to reduce processing time by 30% while maintaining model performance:

- **Full Dataset**: 10,015 dermoscopic images
- **Balanced Subset**: 3,500 images (500 per class) with stratified sampling
- **Mini Dataset**: 1,400 images for rapid prototyping

```bash
# Download and prepare the dataset
python src/data/download_dataset.py --output_dir data/raw
python src/data/prepare_dataset.py --input_dir data/raw --output_dir data/processed
python src/data/create_subset.py --input_dir data/processed --size balanced
```

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.0+ (for GPU training)
- 8GB+ GPU memory recommended

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/multimodal-skin-lesion-detection.git
cd multimodal-skin-lesion-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Training

```bash
# Train the Two-Channel model
python src/training/train.py --config configs/two_channel.yaml

# Train single-channel ResNet152 baseline
python src/training/train.py --config configs/resnet152.yaml

# Train single-channel InceptionV3 baseline
python src/training/train.py --config configs/inceptionv3.yaml
```

### Evaluation

```bash
# Evaluate a trained model
python src/training/evaluate.py \
    --model two_channel \
    --checkpoint results/checkpoints/best_model.pth \
    --data_dir data/processed/test
```

### Inference

```bash
# Run inference on a single image
python src/inference.py \
    --image path/to/skin_image.jpg \
    --model two_channel \
    --checkpoint results/checkpoints/best_model.pth
```

### Hyperparameter Experiments

```bash
# Run learning rate sweep
python src/training/experiment.py --sweep learning_rate --values 1e-5 5e-5 1e-4 5e-4 1e-3

# Run dataset configuration experiments
python src/training/experiment.py --sweep dataset_size --values mini balanced full
```

---

## Experiments

We conducted extensive experiments across multiple dimensions:

### Learning Rate Experiments

| Learning Rate | Two-Channel AUC (%) |
|--------------|---------------------|
| 1e-5 | 88.2 |
| 5e-5 | 90.1 |
| **1e-4** | **91.68** |
| 5e-4 | 89.7 |
| 1e-3 | 85.3 |

### Model Permutations

| Channel A | Channel B | AUC (%) |
|-----------|-----------|---------|
| ResNet152 | InceptionV3 | **91.68** |
| ResNet152 | ResNet152 | 87.4 |
| InceptionV3 | InceptionV3 | 86.9 |
| ResNet50 | InceptionV3 | 89.2 |
| ResNet152 | DenseNet121 | 90.1 |

### Dataset Size Impact

| Dataset | Training Time | AUC (%) |
|---------|--------------|---------|
| Full (10,015) | ~4.5 hrs | 91.68 |
| Balanced (3,500) | ~1.8 hrs | 90.42 |
| Mini (1,400) | ~0.7 hrs | 86.15 |

---

## Project Structure

```
multimodal-skin-lesion-detection/
├── configs/
│   ├── two_channel.yaml          # Two-Channel model config
│   ├── resnet152.yaml            # ResNet152 baseline config
│   └── inceptionv3.yaml          # InceptionV3 baseline config
├── notebooks/
│   ├── 01_data_exploration.ipynb # EDA and visualization
│   ├── 02_model_analysis.ipynb   # Model comparison & results
│   └── 03_grad_cam.ipynb         # Grad-CAM visualizations
├── src/
│   ├── models/
│   │   ├── resnet_channel.py     # ResNet152 channel
│   │   ├── inception_channel.py  # InceptionV3 channel
│   │   └── two_channel.py        # Two-Channel fusion model
│   ├── data/
│   │   ├── dataset.py            # Custom dataset classes
│   │   ├── transforms.py         # Data augmentation pipeline
│   │   ├── download_dataset.py   # Dataset download utility
│   │   ├── prepare_dataset.py    # Preprocessing pipeline
│   │   └── create_subset.py      # Subset creation utility
│   ├── training/
│   │   ├── train.py              # Training loop
│   │   ├── evaluate.py           # Evaluation metrics
│   │   └── experiment.py         # Hyperparameter experiments
│   ├── utils/
│   │   ├── metrics.py            # AUC, F1, accuracy metrics
│   │   ├── visualization.py      # Plotting utilities
│   │   └── logger.py             # Training logger
│   └── inference.py              # Single-image inference
├── tests/
│   ├── test_models.py            # Model unit tests
│   └── test_data.py              # Data pipeline tests
├── results/
│   └── checkpoints/              # Saved model weights
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-model`)
3. Commit your changes (`git commit -am 'Add new model architecture'`)
4. Push to the branch (`git push origin feature/new-model`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [ISIC Archive](https://www.isic-archive.com/) for the skin lesion dataset
- PyTorch team for the deep learning framework
- Authors of ResNet and Inception architectures

---

## Citation

```bibtex
@project{multimodal_skin_lesion,
  title={Multi-Modal Network: Detection of Different Types of Skin Lesions},
  year={2024},
  url={https://github.com/yourusername/multimodal-skin-lesion-detection}
}
```
