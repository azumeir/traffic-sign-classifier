# Traffic Sign Classifier

Recognises 43 types of road sign from the [German Traffic Sign Recognition Benchmark](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) (GTSRB) with PyTorch. It compares a small convolutional network trained from scratch with a pretrained ResNet18.

## Results

Measured at 64x64 pixels. The test set has 12,630 images.

| Model | Test accuracy | Validation accuracy | Learning rate |
|---|---|---|---|
| Custom CNN | **94.13%** | 97.48% | 0.0005 |
| ResNet18, frozen backbone | 51.77% | 62.78% | 0.001 |

![Training curves for the custom CNN](results/performance_curves.png)

The ResNet18 backbone was frozen, so only its new classification head was trained (142,891 of 11.3 million parameters). It was also given 64x64 images, although it was pretrained at 224x224. Both probably held it back, so this result does not show that transfer learning is unsuitable for the task.

## Limitations

**Mirrored training images.** Training flips images horizontally at random, which changes the meaning of some signs: a mirrored "keep right" looks like "keep left". This probably explains much of the weak performance on directional signs:

| Sign | GTSRB class | Test recall |
|---|---|---|
| Dangerous curve to the left | 19 | 0% |
| Road narrows on the right | 24 | 3% |
| Go straight or left | 37 | 20% |
| Keep left | 39 | 57% |

Removing `RandomHorizontalFlip` in `src/data.py` and retraining is the first thing to try. The published results include the flip.

**Optimistic validation score.** GTSRB training images are sequences of near-identical frames of the same sign. The random 80/20 split can put frames from one sequence in both sets, so use the test score to judge the model.

**Class numbering.** Folders are sorted as text (0, 1, 10, 11, ...), so class numbers in the charts and reports are folder positions, not GTSRB class IDs. For example, position 11 is GTSRB class 19.

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS or Linux
pip install -r requirements.txt
```

Download the dataset from the link above and arrange it like this:

```
data/
  Train/<class id>/*.png
  Test/*.png
  Test.csv
```

## Usage

```
python train_custom_cnn.py
python train_pretrained.py        # downloads ImageNet weights on first run
python tune_lr.py custom_cnn      # custom_cnn or pretrained; omit for both
tensorboard --logdir runs
```

Settings are in `configs/`. Charts, reports and metrics are saved to `results/`, and checkpoints to `runs/`.

The trained custom CNN is in `weights/custom_cnn.pth`. From the project folder:

```python
import torch
from src.models.custom_cnn import CustomCNN

model = CustomCNN()
model.load_state_dict(torch.load("weights/custom_cnn.pth", weights_only=True))
model.eval()
```

## Tests

```
pip install pytest
python -m pytest
```

The tests use small generated images, so they need no dataset or download.

## Approach

- **Custom CNN:** four blocks of convolution, batch normalisation, ReLU and max pooling (32 to 256 channels), then three fully connected layers with dropout.
- **Augmentation:** random flips, rotation up to 15 degrees and colour jitter.
- **Training:** Adam, batch size 128, up to 30 epochs, stopping after 5 epochs without improvement.
- **Tuning:** four learning rates per model, 5 epochs each, with a fixed seed.
