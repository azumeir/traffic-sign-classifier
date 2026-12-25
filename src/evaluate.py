# Evaluation utilities - metrics, confusion matrix, failure cases, curves

import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, \
    classification_report

from src.data import NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD


def evaluate_model(model, dataloader, device):
    # Evaluate model on a dataloader, returns (preds, labels, loss, accuracy)
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = model.loss(outputs, targets)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

            correct += (predicted == targets).sum().item()
            total += targets.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total

    return np.array(all_preds), np.array(all_labels), avg_loss, accuracy


def compute_metrics(y_true, y_pred):
    # Compute weighted precision and confusion matrix
    precision = precision_score(y_true, y_pred, average='weighted',
                                zero_division=0)
    cm = confusion_matrix(y_true, y_pred,
                          labels=np.arange(NUM_CLASSES))
    return precision, cm


def print_results(model_name, y_true, y_pred, loss, accuracy):
    # Print evaluation results in a formatted way
    precision, cm = compute_metrics(y_true, y_pred)

    print(f"\n{'=' * 50}")
    print(f"Results for {model_name}")
    print(f"{'=' * 50}")
    print(f"  Loss:      {loss:.6f}")
    print(f"  Accuracy:  {accuracy:.2f}%")
    print(f"  Precision: {precision:.4f}")
    print(f"{'=' * 50}\n")

    return precision, cm


def plot_confusion_matrix(cm, precision, class_names=None,
                          title="Confusion Matrix", save_path=None):
    # Plot annotated confusion matrix heatmap
    n = cm.shape[0]
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'{title}\n(Weighted Precision: {precision*100:.2f}%)',
                 fontsize=14)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(n), rotation=90, fontsize=7)
    ax.set_yticklabels(range(n), fontsize=7)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.close()
    return fig


def save_performance_curves(history, save_path=None):
    # Plot loss and accuracy curves from training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss'); axes[0].legend()

    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Validation')
    axes[1].set_title('Accuracy'); axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)'); axes[1].legend()

    plt.suptitle('Training Performance Curves', fontsize=16,
                 fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Performance curves saved to {save_path}")

    plt.close()
    return fig


def save_failure_cases(model, dataloader, device, class_names=None,
                       save_path=None, num_samples=16):
    # Visualise failure cases where the model predicted incorrectly
    model.eval()
    mean = torch.tensor(list(IMAGENET_MEAN)).view(3, 1, 1)
    std = torch.tensor(list(IMAGENET_STD)).view(3, 1, 1)

    failures = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            incorrect = predicted != targets
            if incorrect.any():
                for i in range(inputs.size(0)):
                    if incorrect[i] and len(failures) < num_samples:
                        img = (inputs[i].cpu() * std + mean).clamp(0, 1)
                        failures.append({
                            'image': img,
                            'true': targets[i].item(),
                            'pred': predicted[i].item(),
                            'conf': torch.softmax(outputs[i], 0).max().item()
                        })
            if len(failures) >= num_samples:
                break

    if not failures:
        print("No failure cases found!")
        return None

    cols = 4
    rows = (len(failures) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))

    for i, f in enumerate(failures):
        r, c = divmod(i, cols)
        ax = axes[r, c] if rows > 1 else axes[c]
        ax.imshow(f['image'].permute(1, 2, 0).numpy())
        tl = class_names[f['true']] if class_names else str(f['true'])
        pl = class_names[f['pred']] if class_names else str(f['pred'])
        ax.set_title(f'True: {tl}\nPred: {pl}\n'
                     f'Conf: {f["conf"]:.2f}',
                     fontsize=8, color='red')
        ax.axis('off')

    for i in range(len(failures), rows * cols):
        r, c = divmod(i, cols)
        ax = axes[r, c] if rows > 1 else axes[c]
        ax.axis('off')

    plt.suptitle('Failure Cases Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Failure cases saved to {save_path}")

    plt.close()
    return fig


def save_classification_report(y_true, y_pred, model_name, save_path):
    # Save sklearn classification report to text file
    report = classification_report(y_true, y_pred, zero_division=0)
    with open(save_path, 'w') as f:
        f.write(f'{model_name}: Test Set Classification Report\n')
        f.write('=' * 60 + '\n')
        f.write(report)
    print(f"Classification report saved to {save_path}")


def save_class_distribution(dataset, save_path):
    # Save class distribution bar chart
    from collections import Counter
    targets = dataset.targets
    counts = Counter(targets)
    classes = sorted(counts.keys())
    vals = [counts[c] for c in classes]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(classes, vals, color='steelblue')
    ax.set_xlabel('Class ID')
    ax.set_ylabel('Number of Images')
    ax.set_title('GTSRB Training Set: Class Distribution')
    ax.set_xticks(classes)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Class distribution saved to {save_path}")


def save_sample_images(dataloader, class_names, save_path):
    # Save grid of sample training images
    mean = torch.tensor(list(IMAGENET_MEAN)).view(3, 1, 1)
    std = torch.tensor(list(IMAGENET_STD)).view(3, 1, 1)

    images, labels = next(iter(dataloader))
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i in range(min(32, len(images))):
        r, c = divmod(i, 8)
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[r, c].imshow(img)
        axes[r, c].set_title(f'Class {labels[i].item()}', fontsize=7)
        axes[r, c].axis('off')
    plt.suptitle('Sample Training Images (with augmentation)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Sample images saved to {save_path}")
