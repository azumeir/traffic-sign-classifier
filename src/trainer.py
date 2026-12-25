# Training loop, validation, early stopping, and TensorBoard logging

import os
import torch
from torch.utils.tensorboard import SummaryWriter


class Trainer:
    # Training manager with TensorBoard logging and early stopping

    def __init__(self, log_dir='runs/experiment', n_epochs=30,
                 patience=5, delta=0.01, checkpoint_path=None):
        self.max_epochs = n_epochs
        self.patience = patience
        self.delta = delta
        self.checkpoint_path = checkpoint_path

        # Create log directory and TensorBoard writer
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

    def fit(self, model, train_loader, valid_loader, device):
        # Train model with early stopping, returns history dict
        model = model.to(device)
        optimizer = model.configure_optimizers()

        best_val_loss = float('inf')
        patience_counter = 0

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
        }

        print(f"\nStarting training for up to {self.max_epochs} epochs...")
        print(f"Early stopping: patience={self.patience}, delta={self.delta}")
        print("-" * 60)

        for epoch in range(self.max_epochs):
            # --- Training phase ---
            train_loss, train_acc = self._train_epoch(
                model, train_loader, optimizer, device)

            # --- Validation phase ---
            val_loss, val_acc = self._validate_epoch(
                model, valid_loader, device)

            # Record history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            # Log to TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)

            # Print epoch summary
            print(f"Epoch {epoch + 1}/{self.max_epochs}  |  "
                  f"Train Loss: {train_loss:.6f}  Acc: {train_acc:.2f}%  |  "
                  f"Val Loss: {val_loss:.6f}  Acc: {val_acc:.2f}%", end='')

            # Early stopping with checkpointing
            if val_loss < best_val_loss - self.delta:
                best_val_loss = val_loss
                patience_counter = 0
                self._save_checkpoint(model, optimizer, best_val_loss)
                print('  [saved]')
            else:
                patience_counter += 1
                print(f"  [{patience_counter}/{self.patience}]")
                if patience_counter >= self.patience:
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break

        print("-" * 60)
        print("Training complete!")

        # Load best model if checkpoint exists
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path,
                                    map_location=device,
                                    weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model (val_loss: "
                  f"{checkpoint['best_loss']:.6f})")

        self.writer.close()
        return history

    def _train_epoch(self, model, train_loader, optimizer, device):
        # Run one training epoch, returns (avg_loss, accuracy%)
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.loss(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)

        avg_loss = total_loss / len(train_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def _validate_epoch(self, model, valid_loader, device):
        # Run one validation epoch, returns (avg_loss, accuracy%)
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in valid_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                loss = model.loss(outputs, targets)

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == targets).sum().item()
                total += targets.size(0)

        avg_loss = total_loss / len(valid_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def _save_checkpoint(self, model, optimizer, best_loss):
        # Save model and optimizer state to checkpoint file
        if self.checkpoint_path:
            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
            }, self.checkpoint_path)
