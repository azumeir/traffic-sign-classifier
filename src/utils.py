# Utility functions - device setup, seeding, config loading

import json
import os
import random

import numpy as np
import torch


def get_device():
    # Returns best available device (CUDA > CPU)
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using device: cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        device = torch.device('cpu')
        print("Using device: cpu")
    return device


def set_seed(seed=42):
    # Set random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # benchmark=True for speed with fixed input sizes
    torch.backends.cudnn.benchmark = True


def load_config(config_path):
    # Load a JSON config file
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def get_project_root():
    # Returns project root directory
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_dir():
    # Returns path to the dataset directory
    root = get_project_root()
    return os.path.join(root, 'data')
