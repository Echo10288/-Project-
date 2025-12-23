"""
Test Script - Batch test cat image classification
"""
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import config
from models import CatClassifier


class CatPredictor:
    """Cat Classification Predictor"""

    def __init__(self, model_path, device=None):
        """
        Args:
            model_path: Model weight file path
            device: Device ('cuda' or 'cpu')
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load model
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)

        # Create model
        self.model = CatClassifier(
            num_classes=checkpoint['config']['num_classes'],
            pretrained=False
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Load configuration
        self.class_names = checkpoint['config']['class_names']
        self.image_size = checkpoint['config']['image_size']
        self.mean = checkpoint['config']['mean']
        self.std = checkpoint['config']['std']

        # Image transformation
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])

        print(f"Model loaded successfully! Device: {self.device}")
        print(f"Classes: {self.class_names}")
        if 'best_val_acc' in checkpoint:
            print(f"Model validation accuracy: {checkpoint['best_val_acc']:.2f}%")

    def predict_single(self, image_path):
        """
        Predict single image

        Args:
            image_path: Image path

        Returns:
            predicted_class: Predicted class name
            confidence: Confidence score
            probabilities: Class probabilities
        """
        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error: Cannot load image {image_path}: {e}")
            return None, None, None

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

        predicted_class = self.class_names[predicted_idx.item()]
        confidence = confidence.item()
        probs_dict = {
            self.class_names[i]: probabilities[0][i].item()
            for i in range(len(self.class_names))
        }

        return predicted_class, confidence, probs_dict

    def predict_batch(self, image_paths):
        """
        Batch predict multiple images

        Args:
            image_paths: List of image paths

        Returns:
            results: List of prediction results
        """
        results = []

        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {Path(image_path).name}")

            predicted_class, confidence, probs = self.predict_single(image_path)

            if predicted_class is None:
                continue

            result = {
                'image_path': image_path,
                'image_name': Path(image_path).name,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': probs
            }
            results.append(result)

            # Print result
            self._print_result(result)

        return results

    def _print_result(self, result):
        """Print single prediction result"""
        print(f"  Prediction: {self._get_display_label(result['predicted_class'])}")
        print(f"  Confidence: {result['confidence'] * 100:.2f}%")
        print(f"  Detailed probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"    - {self._get_display_label(class_name)}: {prob * 100:.2f}%")

    def _get_display_label(self, class_name):
        """Get display label for class"""
        if class_name == 'pet':
            return 'Pet Cat'
        elif class_name == 'stray':
            return 'Stray Cat'
        elif class_name == 'community':
            return 'Community Cat'
        return class_name


def get_image_files(directory):
    """
    Get all image files in directory

    Args:
        directory: Directory path

    Returns:
        image_paths: List of image paths
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    directory = Path(directory)

    if not directory.exists():
        print(f"Error: Directory {directory} does not exist")
        return []

    image_paths = []
    for file in directory.iterdir():
        if file.is_file() and file.suffix.lower() in image_extensions:
            image_paths.append(str(file))

    return sorted(image_paths)


def print_summary(results):
    """Print test summary"""
    if not results:
        print("\nNo successfully predicted images")
        return

    print("\n" + "=" * 70)
    print("TEST SUMMARY".center(70))
    print("=" * 70)

    # Count classes
    class_counts = {}
    for result in results:
        pred_class = result['predicted_class']
        class_counts[pred_class] = class_counts.get(pred_class, 0) + 1

    # Print statistics
    print(f"\nTotal test images: {len(results)}")
    print(f"\nClassification distribution:")
    predictor = CatPredictor.__new__(CatPredictor)
    for class_name, count in class_counts.items():
        label = predictor._get_display_label(class_name)
        print(f"  {label}: {count} images ({count / len(results) * 100:.1f}%)")

    # Average confidence
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    print(f"\nAverage confidence: {avg_confidence * 100:.2f}%")

    # Detailed results table
    print("\nDetailed results:")
    print("-" * 70)
    print(f"{'Image Name':<30} {'Prediction':<20} {'Confidence':<10}")
    print("-" * 70)
    for result in results:
        label = predictor._get_display_label(result['predicted_class'])
        print(f"{result['image_name']:<30} {label:<20} {result['confidence'] * 100:.2f}%")
    print("-" * 70)

    # Generate visualization
    print("\nGenerating prediction visualizations...")
    try:
        from visualize import visualize_predictions
        visualize_predictions(results)
        print("✓ Prediction visualizations saved to 'visualizations/' directory")
    except Exception as e:
        print(f"Warning: Could not generate visualizations: {e}")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description='Cat Classification Test Script')
    parser.add_argument(
        '--model',
        type=str,
        default=str(config.MODEL_DIR / 'best_model.pth'),
        help='Model weight file path'
    )
    parser.add_argument(
        '--images',
        type=str,
        default=str(config.TEST_IMAGES_DIR),
        help='Test image directory or single image path'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device (cuda or cpu)'
    )

    args = parser.parse_args()

    # Check model file
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} does not exist")
        print(f"Please run training script first: python src/train.py")
        sys.exit(1)

    # Create predictor
    print("Initializing predictor...")
    predictor = CatPredictor(args.model, device=torch.device(args.device))

    # Get test images
    images_path = Path(args.images)
    if images_path.is_file():
        # Single image
        image_paths = [str(images_path)]
    elif images_path.is_dir():
        # Directory
        image_paths = get_image_files(images_path)
        if not image_paths:
            print(f"Error: No images found in directory {images_path}")
            print(f"Supported formats: .jpg, .jpeg, .png, .bmp, .gif")
            sys.exit(1)
    else:
        print(f"Error: Path {images_path} does not exist")
        sys.exit(1)

    print(f"\nFound {len(image_paths)} test images")
    print("=" * 70)

    # Batch prediction
    results = predictor.predict_batch(image_paths)

    # Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
