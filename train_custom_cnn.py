"""
Custom CNN Training Script.

Trains a custom CNN on the GTSRB traffic sign dataset,
evaluates on validation and test sets, and generates all
results (confusion matrices, performance curves, failure cases).

Usage:
    python train_custom_cnn.py
"""

import os
import sys
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import get_device, set_seed, load_config
from src.data import get_dataloaders
from src.models.custom_cnn import CustomCNN
from src.trainer import Trainer
from src.evaluate import (evaluate_model, print_results,
                          plot_confusion_matrix, save_performance_curves,
                          save_failure_cases, save_classification_report,
                          save_class_distribution, save_sample_images)


def main():
    # Setup
    set_seed(42)
    device = get_device()
    config = load_config(os.path.join('configs', 'custom_cnn.json'))

    print("\n=== Custom CNN: Traffic Sign Recognition ===")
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

    # Save dataset visualisations
    os.makedirs('results', exist_ok=True)
    save_class_distribution(
        train_loader.dataset.subset.dataset  # underlying ImageFolder
        if hasattr(train_loader.dataset, 'subset')
        else train_loader.dataset.dataset,
        os.path.join('results', 'class_distribution.png')
    )
    save_sample_images(train_loader, class_names,
                       os.path.join('results', 'sample_images.png'))

    # Model
    model = CustomCNN(
        num_classes=config['model']['num_classes'],
        lr=config['model']['lr']
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Train
    run_name = f"CustomCNN_LR{config['model']['lr']}"
    log_dir = os.path.join('runs', run_name)
    trainer = Trainer(
        log_dir=log_dir,
        n_epochs=config['trainer']['epochs'],
        patience=config['trainer']['patience'],
        delta=config['trainer']['delta'],
        checkpoint_path=os.path.join(log_dir, 'best_custom_cnn.pth')
    )
    history = trainer.fit(model, train_loader, valid_loader, device)

    # Evaluate on validation set
    val_preds, val_labels, val_loss, val_acc = evaluate_model(
        model, valid_loader, device)
    val_precision, val_cm = print_results(
        "Custom CNN (Validation)", val_labels, val_preds, val_loss, val_acc)

    # Evaluate on test set
    test_preds, test_labels, test_loss, test_acc = evaluate_model(
        model, test_loader, device)
    test_precision, test_cm = print_results(
        "Custom CNN (Test)", test_labels, test_preds, test_loss, test_acc)

    # Save all results
    print("\nSaving results...")

    plot_confusion_matrix(
        val_cm, val_precision,
        title="Custom CNN: Confusion Matrix (Validation Set)",
        save_path=os.path.join('results', 'cm_validation.png')
    )
    plot_confusion_matrix(
        test_cm, test_precision,
        title="Custom CNN: Confusion Matrix (Test Set)",
        save_path=os.path.join('results', 'cm_test.png')
    )

    save_performance_curves(
        history,
        save_path=os.path.join('results', 'performance_curves.png')
    )

    save_failure_cases(
        model, valid_loader, device, class_names,
        save_path=os.path.join('results', 'failure_cases.png')
    )

    save_classification_report(
        test_labels, test_preds, "Custom CNN",
        os.path.join('results', 'classification_report.txt')
    )

    # Save summary JSON
    summary = {
        'model': 'CustomCNN',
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
        'history': history,
    }
    with open(os.path.join('results', 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to results/summary.json")

    # Final output
    print(f"\n{'=' * 50}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 50}")
    print(f"  Val  Acc: {val_acc:.2f}%  |  Precision: {val_precision:.4f}")
    print(f"  Test Acc: {test_acc:.2f}%  |  Precision: {test_precision:.4f}")
    print(f"\n  Results in: {os.path.abspath('results')}/")
    print(f"  TensorBoard: tensorboard --logdir runs")


if __name__ == '__main__':
    main()
