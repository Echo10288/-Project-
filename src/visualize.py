"""
Visualization Module - Generate professional visualizations for model analysis
"""
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
import numpy as np
from PIL import Image
import config

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


def plot_training_history(history, save_dir=None):
    """
    Plot training history (loss and accuracy curves)

    Args:
        history: Dictionary containing training history
        save_dir: Directory to save plots (defaults to config.VISUALIZATION_DIR)
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Plot Loss
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2, markersize=5)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2, markersize=5)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot Accuracy
    ax2.plot(epochs, history['train_acc'], 'b-o', label='Training Accuracy', linewidth=2, markersize=5)
    ax2.plot(epochs, history['val_acc'], 'r-s', label='Validation Accuracy', linewidth=2, markersize=5)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3)

    # Add best validation accuracy annotation
    best_val_acc = max(history['val_acc'])
    best_epoch = history['val_acc'].index(best_val_acc) + 1
    ax2.axhline(y=best_val_acc, color='g', linestyle='--', alpha=0.5)
    ax2.annotate(f'Best: {best_val_acc:.2f}% (Epoch {best_epoch})',
                 xy=(best_epoch, best_val_acc),
                 xytext=(best_epoch + 1, best_val_acc - 3),
                 fontsize=10,
                 bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    plt.tight_layout()
    save_path = Path(save_dir) / 'training_history.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training history plot to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_dir=None):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR
    if class_names is None:
        class_names = config.CLASS_LABELS_DISPLAY

    # Calculate confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)

    # Calculate percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, square=True, linewidths=1, linecolor='gray')

    # Add percentage annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1f}%)',
                          ha="center", va="center", color="red", fontsize=9)

    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)

    plt.tight_layout()
    save_path = Path(save_dir) / 'confusion_matrix.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to: {save_path}")


def visualize_predictions(results, max_images=8, save_dir=None):
    """
    Visualize prediction results with images

    Args:
        results: List of prediction results
        max_images: Maximum number of images to display
        save_dir: Directory to save visualization
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    # Limit number of images
    results = results[:max_images]
    n_images = len(results)

    # Calculate grid size
    n_cols = 4
    n_rows = (n_images + n_cols - 1) // n_cols

    # Create figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for idx, result in enumerate(results):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        # Load and display image
        try:
            img = Image.open(result['image_path'])
            ax.imshow(img)
        except Exception as e:
            print(f"Warning: Could not load image {result['image_path']}: {e}")
            continue

        # Get display label
        pred_label = 'Pet Cat' if result['predicted_class'] == 'pet' else 'Stray Cat'
        confidence = result['confidence'] * 100

        # Set title with color based on confidence
        color = 'green' if confidence > 80 else 'orange' if confidence > 60 else 'red'
        title = f"{pred_label}\nConfidence: {confidence:.1f}%"
        ax.set_title(title, fontsize=11, fontweight='bold', color=color)
        ax.axis('off')

    # Hide unused subplots
    for idx in range(n_images, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')

    plt.suptitle('Prediction Results', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    save_path = Path(save_dir) / 'prediction_results.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved prediction visualization to: {save_path}")


def plot_class_distribution(results, save_dir=None):
    """
    Plot class distribution bar chart

    Args:
        results: List of prediction results
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    # Count classes
    class_counts = {}
    for result in results:
        pred_class = result['predicted_class']
        label = 'Pet Cat' if pred_class == 'pet' else 'Stray Cat'
        class_counts[label] = class_counts.get(label, 0) + 1

    # Create bar plot
    fig, ax = plt.subplots(figsize=(10, 6))

    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = ['#3498db', '#e74c3c']

    bars = ax.bar(classes, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(count)}\n({count/sum(counts)*100:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_title('Classification Distribution', fontsize=16, fontweight='bold')
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_dir) / 'class_distribution.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved class distribution plot to: {save_path}")


def plot_confidence_distribution(results, save_dir=None):
    """
    Plot confidence score distribution

    Args:
        results: List of prediction results
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    # Extract confidence scores
    confidences = [r['confidence'] * 100 for r in results]

    # Create histogram
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(confidences, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(confidences), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(confidences):.2f}%')
    ax.axvline(np.median(confidences), color='green', linestyle='--', linewidth=2,
               label=f'Median: {np.median(confidences):.2f}%')

    ax.set_title('Confidence Score Distribution', fontsize=16, fontweight='bold')
    ax.set_xlabel('Confidence (%)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_dir) / 'confidence_distribution.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confidence distribution plot to: {save_path}")


def generate_model_performance_report(history, results=None, save_dir=None):
    """
    Generate comprehensive model performance report

    Args:
        history: Training history dictionary
        results: Test results (optional)
        save_dir: Directory to save report
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    fig = plt.figure(figsize=(16, 10))

    # Training history
    ax1 = plt.subplot(2, 3, 1)
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Validation', linewidth=2)
    ax1.set_title('Loss Curve', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(epochs, history['train_acc'], 'b-o', label='Train', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-s', label='Validation', linewidth=2)
    ax2.set_title('Accuracy Curve', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Performance metrics
    ax3 = plt.subplot(2, 3, 3)
    ax3.axis('off')
    best_val_acc = max(history['val_acc'])
    best_epoch = history['val_acc'].index(best_val_acc) + 1
    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]

    metrics_text = f"""
    TRAINING SUMMARY
    {'='*30}

    Best Validation Accuracy:
        {best_val_acc:.2f}% (Epoch {best_epoch})

    Final Training Accuracy:
        {final_train_acc:.2f}%

    Final Validation Accuracy:
        {final_val_acc:.2f}%

    Total Epochs: {len(epochs)}
    """
    ax3.text(0.1, 0.5, metrics_text, fontsize=11, family='monospace',
             verticalalignment='center')

    if results:
        # Class distribution
        ax4 = plt.subplot(2, 3, 4)
        class_counts = {}
        for r in results:
            label = 'Pet' if r['predicted_class'] == 'pet' else 'Stray'
            class_counts[label] = class_counts.get(label, 0) + 1

        ax4.bar(class_counts.keys(), class_counts.values(),
                color=['#3498db', '#e74c3c'], alpha=0.7)
        ax4.set_title('Test Set Class Distribution', fontweight='bold')
        ax4.set_ylabel('Count')
        ax4.grid(axis='y', alpha=0.3)

        # Confidence distribution
        ax5 = plt.subplot(2, 3, 5)
        confidences = [r['confidence'] * 100 for r in results]
        ax5.hist(confidences, bins=15, color='skyblue', edgecolor='black', alpha=0.7)
        ax5.axvline(np.mean(confidences), color='red', linestyle='--', linewidth=2)
        ax5.set_title('Confidence Distribution', fontweight='bold')
        ax5.set_xlabel('Confidence (%)')
        ax5.set_ylabel('Frequency')
        ax5.grid(axis='y', alpha=0.3)

        # Test statistics
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        avg_confidence = np.mean(confidences)
        min_confidence = np.min(confidences)
        max_confidence = np.max(confidences)

        test_stats = f"""
        TEST RESULTS
        {'='*30}

        Total Test Images: {len(results)}

        Average Confidence:
            {avg_confidence:.2f}%

        Min Confidence: {min_confidence:.2f}%
        Max Confidence: {max_confidence:.2f}%

        Class Distribution:
        """
        for label, count in class_counts.items():
            test_stats += f"\n    {label}: {count} ({count/len(results)*100:.1f}%)"

        ax6.text(0.1, 0.5, test_stats, fontsize=11, family='monospace',
                 verticalalignment='center')

    plt.suptitle('Model Performance Report', fontsize=18, fontweight='bold')
    plt.tight_layout()

    save_path = Path(save_dir) / 'performance_report.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved performance report to: {save_path}")


# Enhanced visualize_predictions function to also generate additional plots
def visualize_predictions(results, save_dir=None):
    """
    Generate comprehensive prediction visualizations

    Args:
        results: List of prediction results
        save_dir: Directory to save visualizations
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    # Generate all visualizations
    plot_class_distribution(results, save_dir)
    plot_confidence_distribution(results, save_dir)

    # Visualize sample predictions
    if len(results) > 0:
        # Limit number of images
        results_subset = results[:min(8, len(results))]
        n_images = len(results_subset)

        # Calculate grid size
        n_cols = 4
        n_rows = (n_images + n_cols - 1) // n_cols

        # Create figure
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        for idx, result in enumerate(results_subset):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]

            # Load and display image
            try:
                img = Image.open(result['image_path'])
                ax.imshow(img)
            except Exception as e:
                print(f"Warning: Could not load image {result['image_path']}: {e}")
                continue

            # Get display label
            pred_label = 'Pet Cat' if result['predicted_class'] == 'pet' else 'Stray Cat'
            confidence = result['confidence'] * 100

            # Set title with color based on confidence
            color = 'green' if confidence > 80 else 'orange' if confidence > 60 else 'red'
            title = f"{pred_label}\nConfidence: {confidence:.1f}%"
            ax.set_title(title, fontsize=11, fontweight='bold', color=color)
            ax.axis('off')

        # Hide unused subplots
        for idx in range(n_images, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')

        plt.suptitle('Prediction Results', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()

        save_path = Path(save_dir) / 'prediction_results.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved prediction visualization to: {save_path}")


def plot_roc_curve(fpr, tpr, roc_auc, save_dir=None):
    """
    Plot ROC curve for binary classification

    Args:
        fpr: False positive rate
        tpr: True positive rate
        roc_auc: Area under curve
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_dir) / 'roc_curve.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curve to: {save_path}")


def plot_class_metrics(results, save_dir=None):
    """
    Plot per-class metrics (precision, recall, F1-score)

    Args:
        results: Evaluation results dictionary
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    fig, ax = plt.subplots(figsize=(12, 6))

    classes = config.CLASS_LABELS_DISPLAY
    x = np.arange(len(classes))
    width = 0.25

    # Plot bars
    bars1 = ax.bar(x - width, results['precision_per_class'], width,
                   label='Precision', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, results['recall_per_class'], width,
                   label='Recall', color='#2ecc71', alpha=0.8)
    bars3 = ax.bar(x + width, results['f1_per_class'], width,
                   label='F1-Score', color='#e74c3c', alpha=0.8)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=10)

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 105])

    plt.tight_layout()
    save_path = Path(save_dir) / 'class_metrics.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved class metrics to: {save_path}")


def plot_confidence_histogram(confidences, save_dir=None):
    """
    Plot confidence score histogram

    Args:
        confidences: Array of confidence scores
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    fig, ax = plt.subplots(figsize=(10, 6))

    confidences_percent = confidences * 100

    # Plot histogram
    n, bins, patches = ax.hist(confidences_percent, bins=30, color='skyblue',
                                edgecolor='black', alpha=0.7)

    # Add mean and median lines
    mean_conf = np.mean(confidences_percent)
    median_conf = np.median(confidences_percent)

    ax.axvline(mean_conf, color='red', linestyle='--', linewidth=2,
               label=f'Mean: {mean_conf:.2f}%')
    ax.axvline(median_conf, color='green', linestyle='--', linewidth=2,
               label=f'Median: {median_conf:.2f}%')

    # Color bars by confidence level
    for i, patch in enumerate(patches):
        if bins[i] < 60:
            patch.set_facecolor('#e74c3c')  # Red for low confidence
        elif bins[i] < 80:
            patch.set_facecolor('#f39c12')  # Orange for medium confidence
        else:
            patch.set_facecolor('#2ecc71')  # Green for high confidence

    ax.set_xlabel('Confidence Score (%)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Confidence Score Distribution on Test Set', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_dir) / 'confidence_histogram.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confidence histogram to: {save_path}")


def generate_evaluation_report(results, save_dir=None):
    """
    Generate comprehensive evaluation report with multiple metrics

    Args:
        results: Evaluation results dictionary
        save_dir: Directory to save plot
    """
    if save_dir is None:
        save_dir = config.VISUALIZATION_DIR

    fig = plt.figure(figsize=(18, 12))

    # 1. Overall Metrics (text)
    ax1 = plt.subplot(3, 3, 1)
    ax1.axis('off')
    metrics_text = f"""
    OVERALL METRICS
    {'='*35}

    Accuracy:   {results['accuracy']:.2f}%
    Precision:  {results['precision']:.2f}%
    Recall:     {results['recall']:.2f}%
    F1-Score:   {results['f1']:.2f}%
    """
    if results.get('roc_auc'):
        metrics_text += f"\n    ROC AUC:    {results['roc_auc']:.4f}"

    ax1.text(0.1, 0.5, metrics_text, fontsize=12, family='monospace',
             verticalalignment='center', fontweight='bold')
    ax1.set_title('Overall Performance', fontsize=14, fontweight='bold', pad=10)

    # 2. Per-class accuracy bar chart
    ax2 = plt.subplot(3, 3, 2)
    classes = config.CLASS_LABELS_DISPLAY
    class_accs = []
    cm = results['confusion_matrix']
    for i in range(len(classes)):
        class_acc = cm[i, i] / cm[i, :].sum() * 100 if cm[i, :].sum() > 0 else 0
        class_accs.append(class_acc)

    bars = ax2.bar(classes, class_accs, color=['#3498db', '#e74c3c'], alpha=0.7)
    for bar, acc in zip(bars, class_accs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 105])
    ax2.grid(axis='y', alpha=0.3)

    # 3. Confusion Matrix
    ax3 = plt.subplot(3, 3, 3)
    im = ax3.imshow(cm, interpolation='nearest', cmap='Blues')
    ax3.figure.colorbar(im, ax=ax3)
    ax3.set(xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=classes, yticklabels=classes)
    plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax3.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12, fontweight='bold')

    ax3.set_ylabel('True Label', fontsize=11)
    ax3.set_xlabel('Predicted Label', fontsize=11)
    ax3.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

    # 4. Per-class metrics comparison
    ax4 = plt.subplot(3, 3, 4)
    x = np.arange(len(classes))
    width = 0.25
    ax4.bar(x - width, results['precision_per_class'], width, label='Precision',
            color='#3498db', alpha=0.8)
    ax4.bar(x, results['recall_per_class'], width, label='Recall',
            color='#2ecc71', alpha=0.8)
    ax4.bar(x + width, results['f1_per_class'], width, label='F1-Score',
            color='#e74c3c', alpha=0.8)
    ax4.set_ylabel('Score (%)', fontsize=11)
    ax4.set_title('Per-Class Metrics', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(classes)
    ax4.legend(fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    # 5. Confidence distribution
    ax5 = plt.subplot(3, 3, 5)
    conf_percent = results['confidences'] * 100
    ax5.hist(conf_percent, bins=25, color='skyblue', edgecolor='black', alpha=0.7)
    ax5.axvline(np.mean(conf_percent), color='red', linestyle='--', linewidth=2)
    ax5.set_xlabel('Confidence (%)', fontsize=11)
    ax5.set_ylabel('Frequency', fontsize=11)
    ax5.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)

    # 6. ROC Curve (if available)
    if results.get('roc_auc'):
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(results['fpr'], results['tpr'], color='darkorange', lw=2,
                label=f'ROC (AUC = {results["roc_auc"]:.4f})')
        ax6.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax6.set_xlim([0.0, 1.0])
        ax6.set_ylim([0.0, 1.05])
        ax6.set_xlabel('False Positive Rate', fontsize=11)
        ax6.set_ylabel('True Positive Rate', fontsize=11)
        ax6.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax6.legend(loc="lower right", fontsize=9)
        ax6.grid(True, alpha=0.3)

    # 7. Test Statistics
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')
    stats_text = f"""
    TEST STATISTICS
    {'='*35}

    Total Samples: {len(results['labels'])}

    Confidence Stats:
      Mean:   {np.mean(results['confidences'])*100:.2f}%
      Median: {np.median(results['confidences'])*100:.2f}%
      Min:    {np.min(results['confidences'])*100:.2f}%
      Max:    {np.max(results['confidences'])*100:.2f}%
      Std:    {np.std(results['confidences'])*100:.2f}%
    """
    ax7.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
             verticalalignment='center')
    ax7.set_title('Statistics', fontsize=14, fontweight='bold', pad=10)

    # 8. Class Distribution
    ax8 = plt.subplot(3, 3, 8)
    unique, counts = np.unique(results['labels'], return_counts=True)
    class_names_plot = [classes[i] for i in unique]
    colors_plot = ['#3498db', '#e74c3c'][:len(unique)]
    wedges, texts, autotexts = ax8.pie(counts, labels=class_names_plot, autopct='%1.1f%%',
                                         colors=colors_plot, startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    ax8.set_title('True Label Distribution', fontsize=14, fontweight='bold')

    # 9. Prediction Distribution
    ax9 = plt.subplot(3, 3, 9)
    unique_pred, counts_pred = np.unique(results['predictions'], return_counts=True)
    class_names_pred = [classes[i] for i in unique_pred]
    wedges, texts, autotexts = ax9.pie(counts_pred, labels=class_names_pred, autopct='%1.1f%%',
                                         colors=colors_plot, startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    ax9.set_title('Prediction Distribution', fontsize=14, fontweight='bold')

    plt.suptitle('Comprehensive Evaluation Report', fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()

    save_path = Path(save_dir) / 'evaluation_report.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved evaluation report to: {save_path}")


if __name__ == "__main__":
    print("Visualization module loaded successfully!")
    print("Available functions:")
    print("  - plot_training_history()")
    print("  - plot_confusion_matrix()")
    print("  - visualize_predictions()")
    print("  - plot_class_distribution()")
    print("  - plot_confidence_distribution()")
    print("  - generate_model_performance_report()")
    print("  - plot_roc_curve()")
    print("  - plot_class_metrics()")
    print("  - plot_confidence_histogram()")
    print("  - generate_evaluation_report()")
