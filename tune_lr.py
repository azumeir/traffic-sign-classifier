"""
Learning Rate Grid Search (All Models).

Runs a quick grid search over learning rates for both the Custom CNN
and Pretrained ResNet18. Each configuration trains for a few epochs
and the best LR is selected by lowest validation loss.

Usage:
    python tune_lr.py              # Tune all models
    python tune_lr.py custom_cnn   # Tune Custom CNN only
    python tune_lr.py pretrained   # Tune Pretrained ResNet18 only
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import get_device, set_seed, load_config
from src.data import get_dataloaders
from src.models.custom_cnn import CustomCNN
from src.models.pretrained_resnet import PretrainedResNet
from src.trainer import Trainer

TUNE_EPOCHS = 5  # Quick search: 5 epochs per candidate

# Each model has its own LR range
# Pretrained models need smaller LRs to avoid destroying learned features
MODEL_CONFIGS = {
    'custom_cnn': {
        'name': 'Custom CNN',
        'config_path': os.path.join('configs', 'custom_cnn.json'),
        'lr_candidates': [0.01, 0.001, 0.0005, 0.0001],
        'model_class': CustomCNN,
        'model_kwargs': {},
    },
    'pretrained': {
        'name': 'Pretrained ResNet18',
        'config_path': os.path.join('configs', 'pretrained_resnet.json'),
        'lr_candidates': [0.001, 0.0005, 0.0001, 0.00005],
        'model_class': PretrainedResNet,
        'model_kwargs': {'freeze_features': True},
    },
}


def tune_model(model_key, device):
    """Run LR grid search for a single model."""
    mc = MODEL_CONFIGS[model_key]
    config = load_config(mc['config_path'])
    train_loader, valid_loader, _, _ = get_dataloaders(config)

    results = []

    print(f"\n{'=' * 60}")
    print(f"Learning Rate Tuning: {mc['name']}")
    print(f"Candidates: {mc['lr_candidates']}")
    print(f"Epochs per candidate: {TUNE_EPOCHS}")
    print(f"{'=' * 60}\n")

    for lr in mc['lr_candidates']:
        print(f"\n--- Testing LR = {lr} ---")
        set_seed(42)  # Reset seed for fair comparison

        model = mc['model_class'](
            num_classes=config['model']['num_classes'],
            lr=lr,
            **mc['model_kwargs']
        )

        log_dir = os.path.join('runs', f'{model_key}_tune_lr{lr}')
        trainer = Trainer(
            log_dir=log_dir,
            n_epochs=TUNE_EPOCHS,
            patience=TUNE_EPOCHS,  # No early stopping during tuning
            delta=0.0,
        )

        history = trainer.fit(model, train_loader, valid_loader, device)

        best_val_loss = min(history['val_loss'])
        best_val_acc = max(history['val_acc'])
        results.append({
            'lr': lr,
            'best_val_loss': best_val_loss,
            'best_val_acc': best_val_acc,
        })

        print(f"  Best val loss: {best_val_loss:.6f}")
        print(f"  Best val acc:  {best_val_acc:.2f}%")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"TUNING RESULTS: {mc['name']}")
    print(f"{'=' * 60}")
    print(f"{'LR':<12} {'Best Val Loss':<16} {'Best Val Acc':<14}")
    print(f"{'-' * 42}")

    best_result = None
    for r in results:
        if best_result is None or r['best_val_loss'] < best_result['best_val_loss']:
            best_result = r
        print(f"{r['lr']:<12.6f} {r['best_val_loss']:<16.6f} "
              f"{r['best_val_acc']:<14.2f}")

    print(f"\n>>> Best LR: {best_result['lr']} "
          f"(val_loss: {best_result['best_val_loss']:.6f}, "
          f"val_acc: {best_result['best_val_acc']:.2f}%)")
    print(f"\nUpdate {mc['config_path']} with this LR.")

    return best_result


def main():
    device = get_device()

    # Determine which models to tune
    if len(sys.argv) > 1:
        targets = [sys.argv[1]]
        if targets[0] not in MODEL_CONFIGS:
            print(f"Unknown model: {targets[0]}")
            print(f"Available: {', '.join(MODEL_CONFIGS.keys())}")
            sys.exit(1)
    else:
        targets = list(MODEL_CONFIGS.keys())

    all_results = {}
    for model_key in targets:
        all_results[model_key] = tune_model(model_key, device)

    # Final combined summary
    if len(all_results) > 1:
        print(f"\n{'=' * 60}")
        print(f"COMBINED SUMMARY")
        print(f"{'=' * 60}")
        for key, result in all_results.items():
            name = MODEL_CONFIGS[key]['name']
            print(f"  {name:<25} Best LR: {result['lr']:<10} "
                  f"Val Acc: {result['best_val_acc']:.2f}%")
        print(f"\nUpdate the config files with these LRs, then run "
              f"the training scripts.")


if __name__ == '__main__':
    main()
