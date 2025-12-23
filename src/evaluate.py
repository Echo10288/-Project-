"""
Evaluation Script - Comprehensive evaluation on test set with 500-1000 images
"""
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import config
from models import CatClassifier
from data_loader import get_data_loaders
from visualize import (
    plot_confusion_matrix, plot_roc_curve, plot_class_metrics,
    plot_confidence_histogram, generate_evaluation_report
)


class ModelEvaluator:
    """Comprehensive model evaluator for test set"""

    def __init__(self, model, test_loader, device):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.model.eval()

    def evaluate(self):
        """
        Perform comprehensive evaluation on test set

        Returns:
            results: Dictionary containing all evaluation metrics
        """
        print("\n" + "=" * 70)
        print("EVALUATING MODEL ON TEST SET".center(70))
        print("=" * 70)

        # Collect predictions and true labels
        all_preds = []
        all_labels = []
        all_probs = []
        all_confidences = []

        print(f"\nProcessing {len(self.test_loader.dataset)} test images...")

        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc='Evaluating'):
                images = images.to(self.device)
                labels = labels.to(self.device)

                # Forward pass
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)

                # Get predictions
                confidences, predictions = torch.max(probs, 1)

                # Store results
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())

        # Convert to numpy arrays
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        all_confidences = np.array(all_confidences)

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds) * 100
        precision = precision_score(all_labels, all_preds, average='weighted') * 100
        recall = recall_score(all_labels, all_preds, average='weighted') * 100
        f1 = f1_score(all_labels, all_preds, average='weighted') * 100

        # Per-class metrics
        precision_per_class = precision_score(all_labels, all_preds, average=None) * 100
        recall_per_class = recall_score(all_labels, all_preds, average=None) * 100
        f1_per_class = f1_score(all_labels, all_preds, average=None) * 100

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        # ROC curve (for binary classification)
        if len(config.CLASS_NAMES) == 2:
            fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
            roc_auc = auc(fpr, tpr)
        else:
            fpr, tpr, roc_auc = None, None, None

        # Store results
        results = {
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
            'confidences': all_confidences,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc
        }

        return results

    def print_results(self, results):
        """Print evaluation results in a formatted way"""
        print("\n" + "=" * 70)
        print("EVALUATION RESULTS".center(70))
        print("=" * 70)

        print(f"\nTest Set Size: {len(results['labels'])} images")
        print(f"\n{'='*70}")
        print("OVERALL METRICS".center(70))
        print(f"{'='*70}")
        print(f"Accuracy:  {results['accuracy']:.2f}%")
        print(f"Precision: {results['precision']:.2f}%")
        print(f"Recall:    {results['recall']:.2f}%")
        print(f"F1-Score:  {results['f1']:.2f}%")

        if results['roc_auc'] is not None:
            print(f"ROC AUC:   {results['roc_auc']:.4f}")

        print(f"\n{'='*70}")
        print("PER-CLASS METRICS".center(70))
        print(f"{'='*70}")
        print(f"{'Class':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}")
        print("-" * 70)

        for idx, class_name in enumerate(config.CLASS_LABELS_DISPLAY):
            print(f"{class_name:<15} "
                  f"{results['precision_per_class'][idx]:<15.2f} "
                  f"{results['recall_per_class'][idx]:<15.2f} "
                  f"{results['f1_per_class'][idx]:<15.2f}")

        print(f"\n{'='*70}")
        print("CONFUSION MATRIX".center(70))
        print(f"{'='*70}")
        print("\nTrue \\ Predicted", end="")
        for class_name in config.CLASS_LABELS_DISPLAY:
            print(f"{class_name:>15}", end="")
        print()
        print("-" * 70)

        cm = results['confusion_matrix']
        for idx, class_name in enumerate(config.CLASS_LABELS_DISPLAY):
            print(f"{class_name:<15}", end="")
            for j in range(len(config.CLASS_LABELS_DISPLAY)):
                print(f"{cm[idx][j]:>15}", end="")
            print()

        print(f"\n{'='*70}")
        print("CONFIDENCE STATISTICS".center(70))
        print(f"{'='*70}")
        print(f"Mean Confidence:   {np.mean(results['confidences']) * 100:.2f}%")
        print(f"Median Confidence: {np.median(results['confidences']) * 100:.2f}%")
        print(f"Min Confidence:    {np.min(results['confidences']) * 100:.2f}%")
        print(f"Max Confidence:    {np.max(results['confidences']) * 100:.2f}%")
        print(f"Std Confidence:    {np.std(results['confidences']) * 100:.2f}%")

        # Print classification report
        print(f"\n{'='*70}")
        print("DETAILED CLASSIFICATION REPORT".center(70))
        print(f"{'='*70}")
        print(classification_report(
            results['labels'],
            results['predictions'],
            target_names=config.CLASS_LABELS_DISPLAY,
            digits=4
        ))


def load_trained_model(model_path, device):
    """Load trained model from checkpoint"""
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)

    model = CatClassifier(
        num_classes=checkpoint['config']['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded successfully!")
    if 'best_val_acc' in checkpoint:
        print(f"Model validation accuracy: {checkpoint['best_val_acc']:.2f}%")

    return model


def main():
    """Main evaluation function"""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate model on test set')
    parser.add_argument(
        '--model',
        type=str,
        default=str(config.MODEL_DIR / 'best_model.pth'),
        help='Path to trained model'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for evaluation'
    )

    args = parser.parse_args()

    # Check model file
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found!")
        print("Please train the model first: python train.py")
        return

    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load data
    print("\nLoading dataset with test split...")
    _, _, test_loader = get_data_loaders(
        batch_size=args.batch_size,
        include_test=True
    )

    # Load model
    model = load_trained_model(args.model, device)

    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader, device)

    # Run evaluation
    results = evaluator.evaluate()

    # Print results
    evaluator.print_results(results)

    # Generate visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS".center(70))
    print("=" * 70)

    save_dir = config.VISUALIZATION_DIR

    print("\nGenerating confusion matrix...")
    plot_confusion_matrix(
        results['labels'],
        results['predictions'],
        save_dir=save_dir
    )

    if results['roc_auc'] is not None:
        print("Generating ROC curve...")
        plot_roc_curve(
            results['fpr'],
            results['tpr'],
            results['roc_auc'],
            save_dir=save_dir
        )

    print("Generating per-class metrics...")
    plot_class_metrics(results, save_dir=save_dir)

    print("Generating confidence histogram...")
    plot_confidence_histogram(results['confidences'], save_dir=save_dir)

    print("Generating comprehensive evaluation report...")
    generate_evaluation_report(results, save_dir=save_dir)

    print("\n" + "=" * 70)
    print(f"✓ All visualizations saved to: {save_dir}")
    print("=" * 70)

    print(f"\n{'='*70}")
    print("EVALUATION COMPLETE".center(70))
    print(f"{'='*70}")
    print(f"\nFinal Test Accuracy: {results['accuracy']:.2f}%")
    print(f"Total Test Images: {len(results['labels'])}")
    print(f"\nResults saved to: {save_dir}")


if __name__ == "__main__":
    main()
