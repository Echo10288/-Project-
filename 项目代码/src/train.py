"""
Training Script - Train cat classification model
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import config
from models import get_model
from data_loader import get_data_loaders


class Trainer:
    """Model Trainer"""

    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.LEARNING_RATE
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=3
        )

        # Early stopping
        self.best_val_acc = 0.0
        self.patience_counter = 0

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def train_epoch(self):
        """Train one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validating')
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * correct / total:.2f}%'
                })

        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self, num_epochs=None):
        """Complete training process"""
        if num_epochs is None:
            num_epochs = config.NUM_EPOCHS

        print(f"\nStarting training for {num_epochs} epochs")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 60)

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_loss, val_acc = self.validate()

            # Update learning rate
            self.scheduler.step(val_acc)

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # Print results
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > self.best_val_acc:
                improvement = val_acc - self.best_val_acc
                self.best_val_acc = val_acc
                self.patience_counter = 0
                if config.SAVE_BEST_MODEL:
                    self.save_model('best_model.pth')
                    print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%, +{improvement:.2f}%)")
                print(f"✓ Early stopping patience reset: 0/{config.EARLY_STOPPING_PATIENCE}")
            else:
                self.patience_counter += 1
                print(f"⚠ No improvement. Early stopping patience: {self.patience_counter}/{config.EARLY_STOPPING_PATIENCE}")

            # Early stopping
            if self.patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n{'='*60}")
                print(f"EARLY STOPPING TRIGGERED!")
                print(f"Val accuracy hasn't improved for {self.patience_counter} consecutive epochs")
                print(f"Best validation accuracy achieved: {self.best_val_acc:.2f}%")
                print(f"{'='*60}")
                break

        # Training completed
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"Training completed! Time elapsed: {elapsed_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")

        # Save final model
        self.save_model('final_model.pth')

        return self.history

    def save_model(self, filename):
        """Save model"""
        save_path = config.MODEL_DIR / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': {
                'num_classes': config.NUM_CLASSES,
                'class_names': config.CLASS_NAMES,
                'image_size': config.IMAGE_SIZE,
                'mean': config.MEAN,
                'std': config.STD
            }
        }, save_path)
        print(f"Model saved to: {save_path}")


def main():
    """Main function"""
    print("Initializing training...")

    # Set device (prioritize MPS for Mac, then CUDA, then CPU)
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using device: MPS (Mac GPU)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using device: CUDA (NVIDIA GPU)")
    else:
        device = torch.device('cpu')
        print("Using device: CPU")
        print("Warning: Training on CPU will be slow. Consider using GPU if available.")

    # Load data
    print("\nLoading dataset...")
    train_loader, val_loader = get_data_loaders()

    # Create model
    print("\nCreating model...")
    model = get_model(device=device)

    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, device)

    # Start training
    history = trainer.train()

    print("\nTraining history:")
    for epoch in range(len(history['train_acc'])):
        print(f"Epoch {epoch + 1}: "
              f"Train Acc: {history['train_acc'][epoch]:.2f}%, "
              f"Val Acc: {history['val_acc'][epoch]:.2f}%")

    # Generate visualizations
    print("\nGenerating training visualizations...")
    try:
        from visualize import plot_training_history
        plot_training_history(history)
        print("✓ Training visualizations saved to 'visualizations/' directory")
    except Exception as e:
        print(f"Warning: Could not generate visualizations: {e}")


if __name__ == "__main__":
    main()
