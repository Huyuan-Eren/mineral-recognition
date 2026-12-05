import numpy as np
import pytest
import torch

from training.oof_evaluate import summarize, tiled_mask


def test_summarize_excludes_absent_classes_from_mineral_mean():
    cm = np.array(
        [
            [2, 1, 0],
            [0, 3, 0],
            [0, 0, 0],
        ]
    )
    names = ["background", "quartz", "calcite"]
    report = summarize(
        cm, names, [{"fold": 0, "image": "a.jpg", "pixel_accuracy": 5 / 6}]
    )

    assert report["per_class"]["calcite"]["iou"] is None
    assert report["per_class"]["background"]["iou"] == pytest.approx(2 / 3)
    assert report["mean_iou_minerals"] == pytest.approx(0.75)
    assert report["present_classes"] == ["background", "quartz"]
    assert report["pixel_accuracy"] == pytest.approx(5 / 6)


class ConstantModel(torch.nn.Module):
    def __init__(self, class_index):
        super().__init__()
        self.class_index = class_index

    def forward(self, inputs):
        logits = torch.zeros(
            inputs.shape[0], 2, inputs.shape[2], inputs.shape[3]
        )
        logits[:, self.class_index] = 3.0
        return logits


def test_tiled_mask_matches_processed_size():
    mask = tiled_mask(
        ConstantModel(1),
        np.zeros((300, 400, 3), dtype=np.uint8),
        2,
        64,
        200,
        0.125,
        4,
        "cpu",
    )
    assert mask.shape == (150, 200)
    assert np.all(mask == 1)
