"""
Pretrained ResNet18 Training Script.

Trains a pretrained ResNet18 (transfer learning) on the GTSRB
traffic sign dataset, evaluates on validation and test sets,
and generates all results.

Usage:
    python train_pretrained.py
"""

import os
import sys
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import get_device, set_seed, load_config
from src.data import get_dataloaders
from src.models.pretrained_resnet import PretrainedResNet
from src.trainer import Trainer
from src.evaluate import (evaluate_model, print_results,
                          plot_confusion_matrix, save_performance_curves,
                          save_failure_cases, save_classification_report)


def main():
    # Setup
    set_seed(42)
    device = get_device()
    config = load_config(os.path.join('configs', 'pretrained_resnet.json'))

    print("\n=== Pretrained ResNet18: Traffic Sign Recognition ===")
    print(f"Config: lr={config['model']['lr']}, "
          f"batch_size={config['loader']['batch_size']}, "
          f"epochs={config['trainer']['epochs']}, "
          f"image_size={config['img']['height']}x{config['img']['width']}")

    # Data
    train_loader, valid_loader, test_loader, class_names = \
        get_dataloaders(config)
    print(f"Train: {len(train_loader.dataset)} images")
    print(f"Valid: {len(valid_loader.dataset)} images")
    print(f"Test:  {len(test_loader.dataset)} images")
    print(f"Classes: {len(class_names)}")

    # Model
    model = PretrainedResNet(
        num_classes=config['model']['num_classes'],
        lr=config['model']['lr'],
        freeze_features=True
    )
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
    print(f"\nTotal parameters:     {total_params:,}")
    print(f"Trainable parameters: {train_params:,}")
    print(f"Frozen parameters:    {total_params - train_params:,}")

    # Train
    log_dir = os.path.join('runs', 'pretrained')
    trainer = Trainer(
        log_dir=log_dir,
        n_epochs=config['trainer']['epochs'],
        patience=config['trainer']['patience'],
        delta=config['trainer']['delta'],
        checkpoint_path=os.path.join(log_dir, 'best_pretrained.pth')
    )
    history = trainer.fit(model, train_loader, valid_loader, device)

    # Evaluate on validation set
    val_preds, val_labels, val_loss, val_acc = evaluate_model(
        model, valid_loader, device)
    val_precision, val_cm = print_results(
        "Pretrained ResNet18 (Validation)", val_labels, val_preds,
        val_loss, val_acc)

    # Evaluate on test set
    test_preds, test_labels, test_loss, test_acc = evaluate_model(
        model, test_loader, device)
    test_precision, test_cm = print_results(
        "Pretrained ResNet18 (Test)", test_labels, test_preds,
        test_loss, test_acc)

    # Save all results
    results_dir = os.path.join('results', 'pretrained')
    os.makedirs(results_dir, exist_ok=True)
    print(f"\nSaving results to {results_dir}...")

    plot_confusion_matrix(
        val_cm, val_precision,
        title="Pretrained ResNet18: Confusion Matrix (Validation Set)",
        save_path=os.path.join(results_dir, 'cm_validation.png')
    )
    plot_confusion_matrix(
        test_cm, test_precision,
        title="Pretrained ResNet18: Confusion Matrix (Test Set)",
        save_path=os.path.join(results_dir, 'cm_test.png')
    )

    save_performance_curves(
        history,
        save_path=os.path.join(results_dir, 'performance_curves.png')
    )

    save_failure_cases(
        model, valid_loader, device, class_names,
        save_path=os.path.join(results_dir, 'failure_cases.png')
    )

    save_classification_report(
        test_labels, test_preds, "Pretrained ResNet18",
        os.path.join(results_dir, 'classification_report.txt')
    )

    # Save summary JSON
    summary = {
        'model': 'PretrainedResNet18',
        'config': config,
        'validation': {
            'loss': round(val_loss, 6),
            'accuracy': round(val_acc, 2),
            'precision': round(val_precision, 4),
        },
        'test': {
            'loss': round(test_loss, 6),
            'accuracy': round(test_acc, 2),
            'precision': round(test_precision, 4),
        },
        'epochs_trained': len(history['train_loss']),
        'total_params': total_params,
        'trainable_params': train_params,
        'history': history,
    }
    with open(os.path.join(results_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {results_dir}/summary.json")

    # Final output
    print(f"\n{'=' * 50}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 50}")
    print(f"  Val  Acc: {val_acc:.2f}%  |  Precision: {val_precision:.4f}")
    print(f"  Test Acc: {test_acc:.2f}%  |  Precision: {test_precision:.4f}")
    print(f"\n  Results in: {os.path.abspath(results_dir)}/")
    print(f"  TensorBoard: tensorboard --logdir runs")


if __name__ == '__main__':
    main()
