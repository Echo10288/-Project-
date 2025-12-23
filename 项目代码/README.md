# CNN-Based Stray Cat vs Pet Cat Classification System

A deep learning-based image classification system using EfficientNet-B0 transfer learning to distinguish between stray cats and pet cats.

**Achieved Performance: 94.07% Test Accuracy (405 test images)**

---

## 📋 Quick Start - Project Requirements

This project meets all assignment requirements for GitHub repository submission:

### ✅ 1) [Requirements: Software](#requirements-software)
Complete environment configuration and dependency installation instructions

### ✅ 2) [Pretrained Models](#pretrained-models)
Trained model parameters available for download (`best_model.pth` - 16MB, 94.07% accuracy)

### ✅ 3) [Preparation for Testing](#preparation-for-testing)
Detailed commands and instructions for running code tests

---

## Table of Contents

- [Quick Start - Project Requirements](#-quick-start---project-requirements)
- [Project Overview](#project-overview)
- [Requirements: Software](#requirements-software)
- [Pretrained Models](#pretrained-models)
- [Preparation for Testing](#preparation-for-testing)
- [Features](#features)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Evaluation Results](#evaluation-results)
- [Visualization](#visualization)
- [Configuration](#configuration)
- [FAQ](#faq)

## Project Overview

This project implements a Convolutional Neural Network (CNN) for binary classification of cat images, determining whether a cat is a pet cat or a stray cat. The model leverages transfer learning with EfficientNet-B0, pretrained on ImageNet, to achieve high accuracy with efficient training.

**Key Highlights:**
- Transfer learning with EfficientNet-B0
- **Test Accuracy: 94.07%** (significantly exceeds 80% target)
- **ROC AUC: 0.9874** (near-perfect discrimination)
- Test Set: 405 images
- Comprehensive visualization tools
- Batch image testing capability
- Professional analysis reports

## Features

- **Transfer Learning**: Utilizes pretrained EfficientNet-B0 for efficient and accurate classification
- **Data Augmentation**: Implements random flip, rotation, and color jitter for better generalization
- **Early Stopping**: Prevents overfitting with patience-based early stopping
- **Learning Rate Scheduling**: Automatic learning rate adjustment based on validation performance
- **Batch Testing**: Support for testing multiple images simultaneously
- **Professional Visualizations**:
  - Training history plots (loss and accuracy curves)
  - Confusion matrix
  - Prediction result visualizations
  - Class distribution analysis
  - Confidence score distribution
  - Comprehensive performance reports

## Requirements: Software

### System Requirements

**Operating System:**
- macOS (tested with MPS GPU acceleration)
- Linux (CUDA GPU support)
- Windows (CUDA GPU support)

**Hardware:**
- **Minimum:** CPU with 8GB RAM
- **Recommended:** GPU (NVIDIA CUDA or Apple Silicon MPS) with 8GB+ RAM
- **Storage:** 500MB for code and dependencies, 200MB for dataset

**Software Requirements:**
- Python 3.8 or higher
- pip package manager
- Git (for cloning repository)

### Environment Setup

**Step 1: Clone the repository**
```bash
git clone https://github.com/your-username/cat-classification.git
cd cat-classification
```

**Step 2: Install dependencies**
```bash
pip install -r requirements.txt
```

**Main Dependencies:**
```
torch>=2.0.0
torchvision>=0.15.0
Pillow>=9.0.0
matplotlib>=3.5.0
seaborn>=0.12.0
scikit-learn>=1.2.0
tqdm>=4.65.0
numpy>=1.24.0
```

**Step 3: Verify installation**
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

## Pretrained Models

### Download Trained Model

The trained model checkpoint is available for download:

**Model Information:**
- **Model Name:** `best_model.pth`
- **Location:** `models/saved/best_model.pth`
- **Model Size:** ~16 MB
- **Architecture:** EfficientNet-B0 (transfer learning)
- **Validation Accuracy:** 93.44%
- **Test Accuracy:** 94.07%
- **ROC AUC:** 0.9874

### Model Download Options

**Option 1: GitHub Release (Recommended)**
```bash
# Download from GitHub releases
wget https://github.com/your-username/cat-classification/releases/download/v1.0/best_model.pth -O models/saved/best_model.pth
```

**Option 2: Direct Download**
- Navigate to the [Releases page](https://github.com/your-username/cat-classification/releases)
- Download `best_model.pth`
- Place it in the `models/saved/` directory

**Option 3: Train Your Own Model**
```bash
cd src
python train.py
```
The trained model will be automatically saved to `models/saved/best_model.pth`

### Model Files Included

After training or downloading, you should have:
```
models/saved/
├── best_model.pth      # Best performing model (highest validation accuracy)
└── final_model.pth     # Final model after all epochs (generated during training)
```

**Model Checkpoint Contents:**
- Model architecture state dictionary
- Optimizer state dictionary
- Best validation accuracy
- Training history
- Configuration parameters (image size, normalization values, class names)

## Preparation for Testing

### Quick Start Testing Guide

Follow these steps to test the model on your own images:

**Step 1: Verify model file exists**
```bash
ls -lh models/saved/best_model.pth
```
If the file doesn't exist, download it from releases or train the model first.

**Step 2: Prepare test images**
```bash
# Create test directory if it doesn't exist
mkdir -p test_images

# Copy your test images to the directory
cp /path/to/your/cat/images/*.jpg test_images/
```

**Step 3: Run testing**
```bash
cd src
python test.py --images ../test_images
```

### Testing Commands

**Test a single image:**
```bash
cd src
python test.py --images /path/to/cat_image.jpg
```

**Test multiple images in a directory:**
```bash
cd src
python test.py --images ../test_images
```

**Test with specific model:**
```bash
cd src
python test.py --images ../test_images --model ../models/saved/best_model.pth
```

**Test with CPU (disable GPU):**
```bash
cd src
python test.py --images ../test_images --device cpu
```

### Expected Test Output

```
Initializing predictor...
Loading model from ../models/saved/best_model.pth...
Model loaded successfully! Device: mps
Classes: ['Pet Cat', 'Stray Cat']
Model validation accuracy: 93.44%

Found 8 test images
======================================================================

[1/8] Processing: cat_001.jpg
  Prediction: Pet Cat
  Confidence: 95.23%
  Detailed probabilities:
    - Pet Cat: 95.23%
    - Stray Cat: 4.77%

[2/8] Processing: cat_002.jpg
  Prediction: Stray Cat
  Confidence: 88.56%
  ...

======================================================================
                          TEST SUMMARY
======================================================================

Total test images: 8
Classification distribution:
  Pet Cat: 5 images (62.5%)
  Stray Cat: 3 images (37.5%)

Average confidence: 91.23%

✓ Prediction visualizations saved to 'visualizations/' directory
```

### Supported Image Formats

The system supports the following image formats:
- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- GIF (.gif)

## Project Structure

```
.
├── datasets/              # Dataset directory
│   └── archive/
│       └── LostCat-PS/
│           ├── pet/       # Pet cat images (1,009 images)
│           └── stray/     # Stray cat images (1,010 images)
├── src/                   # Source code
│   ├── config.py          # Configuration file
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── models.py          # Model definition
│   ├── train.py           # Training script
│   ├── test.py            # Testing script
│   ├── evaluate.py        # Comprehensive evaluation script
│   └── visualize.py       # Visualization module
├── models/saved/          # Saved model checkpoints
│   └── best_model.pth     # Trained model (download or train)
├── visualizations/        # Generated visualization plots
├── test_images/           # Directory for test images
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Training

### Training the Model

To train the model from scratch:

```bash
cd src
python train.py
```

**Training Configuration** (can be modified in `src/config.py`):
- Epochs: 30 (with early stopping)
- Batch size: 32
- Learning rate: 0.001
- Image size: 224×224
- Train/Validation/Test split: 60%/20%/20%
- Early stopping patience: 5 epochs

**Training Features:**
- GPU acceleration (MPS for Mac, CUDA for NVIDIA)
- Automatic early stopping to prevent overfitting
- Learning rate scheduling (ReduceLROnPlateau)
- Data augmentation (random flip, rotation, color jitter)
- Real-time training progress display with tqdm

**Expected Training Time:**
- Apple Silicon (M1/M2) with MPS: 10-15 minutes
- NVIDIA GPU (RTX 3060): 15-20 minutes
- CPU: 4-6 hours

**Training Output:**
- Best model saved to: `models/saved/best_model.pth`
- Final model saved to: `models/saved/final_model.pth`
- Training visualizations saved to: `visualizations/training_history.png`

### Comprehensive Evaluation

To evaluate the trained model on the test set (405 images):

```bash
cd src
python evaluate.py
```

This will generate:
- Confusion matrix
- ROC curve
- Per-class metrics
- Confidence histogram
- Comprehensive evaluation report (9-panel visualization)

All results saved to `visualizations/` directory.

## Evaluation Results

### Test Set Performance (405 Images)

The model was evaluated on a held-out test set of 405 images, achieving exceptional performance:

**Overall Metrics:**
| Metric | Value |
|--------|-------|
| **Test Accuracy** | **94.07%** |
| **Precision** | 94.09% |
| **Recall** | 94.07% |
| **F1-Score** | 94.07% |
| **ROC AUC** | **0.9874** |

**Per-Class Performance:**
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Pet Cat | 94.79% | 92.86% | 93.81% | 196 |
| Stray Cat | 93.43% | 95.22% | 94.31% | 209 |

**Confusion Matrix:**
```
                 Predicted
              Pet Cat  Stray Cat
Actual Pet      182       14      (92.86% accuracy)
       Stray     10      199      (95.22% accuracy)
```

**Classification Errors:**
- Pet Cat misclassified as Stray: 14 images (7.1%)
- Stray Cat misclassified as Pet: 10 images (4.8%)
- Total errors: 24 out of 405 images (5.93%)

**Confidence Statistics:**
- Mean Confidence: 90.42%
- Median Confidence: 95.80%
- Confidence Range: 50.06% - 99.96%
- Standard Deviation: 12.18%

**Key Findings:**
- The model shows excellent discrimination ability (ROC AUC = 0.9874)
- Very balanced performance between both classes
- High confidence in predictions (median 95.80%)
- Stray cat detection is slightly more accurate (95.22%) than pet cat (92.86%)
- Only 24 misclassifications out of 405 test images

### Visualization Outputs

All evaluation visualizations are saved in the `visualizations/` directory:

1. **evaluation_report.png** - Comprehensive 9-panel report including:
   - Overall performance metrics
   - Per-class accuracy
   - Confusion matrix
   - Per-class metrics (precision, recall, F1)
   - Confidence distribution histogram
   - ROC curve
   - Test statistics
   - True label distribution
   - Prediction distribution

2. **confusion_matrix.png** - Detailed confusion matrix with percentages

3. **roc_curve.png** - ROC curve with AUC = 0.9874

4. **confidence_histogram.png** - Distribution of prediction confidence scores

5. **class_metrics.png** - Bar charts comparing precision, recall, and F1-score for each class

## Model Architecture

**Base Model:** EfficientNet-B0 (pretrained on ImageNet)

**Architecture Details:**
- **Backbone:** EfficientNet-B0 convolutional layers (frozen during initial training)
- **Classifier:** Custom fully connected layer
  - Dropout (p=0.2)
  - Linear layer (1280 → 2 classes)
- **Input Size:** 224×224×3
- **Output:** 2 classes (Pet Cat, Stray Cat)

**Training Strategy:**
1. **Transfer Learning:** Freeze backbone, train classifier only
2. **Optimizer:** Adam (lr=0.001)
3. **Loss Function:** Cross-Entropy Loss
4. **Learning Rate Scheduler:** ReduceLROnPlateau
5. **Data Augmentation:** Random flip, rotation, color jitter

**Parameter Count:**
- Total parameters: ~4 million
- Trainable parameters: ~5,000 (initial training)

## Visualization

The system automatically generates professional visualizations for both training and evaluation:

### Training Visualizations

1. **Training History Plot** (`training_history.png`)
   - Loss curves (training vs validation)
   - Accuracy curves (training vs validation)
   - Best validation accuracy annotation
   - Epoch-by-epoch progress

### Evaluation Visualizations

2. **Comprehensive Evaluation Report** (`evaluation_report.png`)
   - 9-panel comprehensive dashboard
   - Overall metrics, confusion matrix, ROC curve
   - Per-class metrics, confidence distribution
   - Test statistics and label distributions

3. **Confusion Matrix** (`confusion_matrix.png`)
   - Detailed classification results
   - Percentages for each cell
   - Color-coded heatmap

4. **ROC Curve** (`roc_curve.png`)
   - Receiver Operating Characteristic curve
   - AUC score visualization
   - Comparison with random classifier

5. **Confidence Histogram** (`confidence_histogram.png`)
   - Distribution of prediction confidence scores
   - Mean and median confidence markers
   - Color-coded by confidence level

6. **Class Metrics** (`class_metrics.png`)
   - Per-class precision, recall, and F1-score
   - Side-by-side comparison bar charts

### Testing Visualizations

7. **Prediction Results** (`prediction_results.png`)
   - Visual display of test images
   - Predicted labels with confidence scores
   - Color-coded by prediction correctness

All visualizations are saved in the `visualizations/` directory with high resolution (300 DPI).

## Performance Summary

**Achieved Performance Metrics:**

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **94.07%** |
| **Validation Accuracy** | 93.44% |
| **ROC AUC** | 0.9874 |
| Training Time (MPS GPU) | 10-15 minutes |
| Training Time (NVIDIA GPU) | 15-20 minutes |
| Training Time (CPU) | 4-6 hours |
| Inference Time (GPU) | <50ms per image |
| Inference Time (CPU) | ~200ms per image |
| Model Size | ~16 MB |
| Total Parameters | 4,010,110 |
| Trainable Parameters | 2,562 (initial training) |

**Performance Highlights:**
- ✓ **Exceeds target**: 94.07% test accuracy (target was 80%)
- ✓ **Near-perfect discrimination**: ROC AUC of 0.9874
- ✓ **Balanced performance**: Both classes perform similarly well (92-95%)
- ✓ **High confidence**: Median confidence of 95.80%
- ✓ **Fast training**: 10-15 minutes on Apple Silicon
- ✓ **Efficient model**: Only 16 MB model size
- ✓ **Minimal errors**: Only 24 misclassifications out of 405 test images (5.93%)

**Advantages:**
- Exceptional accuracy through EfficientNet-B0 transfer learning
- Very fast training time with GPU acceleration
- Fast inference speed suitable for real-time applications
- Robust to various image conditions and lighting
- Excellent generalization with data augmentation
- High confidence predictions indicate model reliability

## Configuration

All configuration parameters are in `src/config.py`:

```python
# Training Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 0.001

# Data Split
TRAIN_SPLIT = 0.8  # 80% training
VAL_SPLIT = 0.2    # 20% validation

# Early Stopping
EARLY_STOPPING_PATIENCE = 5

# Image Parameters
IMAGE_SIZE = 224
```

## FAQ

### Q: Do I need to label my images?
**A:** No! The images are automatically labeled based on their folder structure. Images in the `pet/` folder are labeled as pet cats, and images in the `stray/` folder are labeled as stray cats.

### Q: What if I get "CUDA out of memory" error?
**A:** Reduce `BATCH_SIZE` in `config.py` to 16 or 8.

### Q: Can I train without a GPU?
**A:** Yes! The system will automatically use CPU, but training will take longer (4-6 hours vs 2-3 hours).

### Q: How can I improve accuracy?
**A:** Try:
1. Increase `NUM_EPOCHS` to train longer
2. Unfreeze backbone layers for fine-tuning
3. Add more data augmentation
4. Use a larger model (e.g., EfficientNet-B2)

### Q: The model file doesn't exist when testing?
**A:** Run `python train.py` first to train and save the model.

### Q: What image formats are supported?
**A:** The system supports .jpg, .jpeg, .png, .bmp, and .gif formats.

### Q: How do I test with my own images?
**A:** Simply place your images in the `test_images/` directory and run:
```bash
cd src
python test.py --images ../test_images
```

## License

This project is for educational purposes (graduation thesis).

## Author

Graduation Thesis Project - CNN-Based Stray Cat vs Pet Cat Classification System

---

**Note:** This system is designed for research and educational purposes. For production deployment, additional considerations such as model optimization, API development, and robust error handling should be implemented.
