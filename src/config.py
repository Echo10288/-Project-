"""
Configuration File - Stray Cat vs Pet Cat Classification System
"""
import os
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).parent.parent

# Dataset path (using binary classification dataset LostCat-PS)
DATA_DIR = BASE_DIR / "datasets" / "archive" / "LostCat-PS" / "LostCat-PS"

# Model save paths
MODEL_DIR = BASE_DIR / "models" / "saved"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
VISUALIZATION_DIR = BASE_DIR / "visualizations"

# Create necessary directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

# Class labels
CLASS_NAMES = ['pet', 'stray']  # 0: pet cat, 1: stray cat
CLASS_LABELS_DISPLAY = ['Pet Cat', 'Stray Cat']  # For visualization

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
NUM_WORKERS = 4  # Number of data loading threads

# Data split ratios
TRAIN_SPLIT = 0.6  # 60% training set
VAL_SPLIT = 0.2    # 20% validation set
TEST_SPLIT = 0.2   # 20% test set (approximately 400 images)

# Image parameters
IMAGE_SIZE = 224  # EfficientNet-B0 standard input size
MEAN = [0.485, 0.456, 0.406]  # ImageNet standard mean
STD = [0.229, 0.224, 0.225]   # ImageNet standard std

# Model parameters
MODEL_NAME = 'efficientnet_b0'
NUM_CLASSES = 2
PRETRAINED = True  # Use pretrained weights

# Training settings
DEVICE = 'cuda'  # Will automatically switch to CPU if no GPU available
EARLY_STOPPING_PATIENCE = 5  # Early stopping patience
SAVE_BEST_MODEL = True

# Testing parameters
TEST_IMAGES_DIR = BASE_DIR / "test_images"  # Directory for test images
CONFIDENCE_THRESHOLD = 0.5  # Confidence threshold
