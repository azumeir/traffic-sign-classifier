from pathlib import Path

import pytest
import torch
from PIL import Image

import src.data
from src.evaluate import evaluate_model
from src.models import CustomCNN
from src.models import pretrained_resnet
from src.trainer import Trainer

WEIGHTS = Path(__file__).parents[1] / "weights" / "custom_cnn.pth"


@pytest.fixture
def loaders(tmp_path, monkeypatch):
    (tmp_path / "Test").mkdir()
    rows = ["ClassId,Path"]
    for class_id in range(43):
        folder = tmp_path / "Train" / str(class_id)
        folder.mkdir(parents=True)
        image = Image.new("RGB", (32, 32), (class_id * 5, 90, 200))
        for n in range(5):
            image.save(folder / f"{n}.png")
        image.save(tmp_path / "Test" / f"{class_id}.png")
        rows.append(f"{class_id},Test/{class_id}.png")
    (tmp_path / "Test.csv").write_text("\n".join(rows))
    monkeypatch.setattr(src.data, "get_data_dir", lambda: str(tmp_path))
    return src.data.get_dataloaders({
        "img": {"height": 64, "width": 64},
        "loader": {"batch_size": 16, "num_workers": 0, "shuffle": True},
    })


def test_test_labels_use_the_same_numbering_as_training(loaders):
    _, _, test, class_names = loaders
    for class_id in range(43):
        _, label = test.dataset[class_id]
        assert class_names[label] == str(class_id)


def test_training_reloads_best_checkpoint_and_scores_every_image(
        loaders, tmp_path):
    train, valid, test, _ = loaders
    checkpoint = tmp_path / "run" / "best.pth"
    trainer = Trainer(log_dir=str(tmp_path / "run"), n_epochs=1,
                      checkpoint_path=str(checkpoint))
    model = CustomCNN()
    history = trainer.fit(model, train, valid, torch.device("cpu"))
    preds, *_ = evaluate_model(model, test, torch.device("cpu"))

    assert checkpoint.exists()
    assert len(history["val_loss"]) == 1
    assert len(preds) == 43


def test_published_weights_load():
    model = CustomCNN()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 3, 64, 64)).shape == (1, 43)


def test_pretrained_model_trains_only_the_new_head(monkeypatch):
    build = pretrained_resnet.resnet18
    monkeypatch.setattr(pretrained_resnet, "resnet18", lambda weights: build())
    model = pretrained_resnet.PretrainedResNet()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 142_891
