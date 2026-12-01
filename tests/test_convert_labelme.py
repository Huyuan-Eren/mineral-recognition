import csv
import json

import cv2
import numpy as np

from training.convert_labelme import convert_dataset, imread_u, rasterize_shapes


def shapes_fixture():
    return [
        {"label": "Quartz", "shape_type": "polygon", "points": [[10, 10], [90, 10], [90, 90], [10, 90]]},
        {"label": "Calcite", "shape_type": "polygon", "points": [[40, 40], [60, 40], [60, 60], [40, 60]]},
        {"label": "Pore", "shape_type": "polygon", "points": [[0, 0], [20, 0], [20, 20], [0, 20]]},
        {"label": "Dolomite", "shape_type": "rectangle", "points": [[70, 70], [90, 80]]},
    ]


def test_smaller_polygon_overwrites_larger():
    mask = rasterize_shapes(
        shapes_fixture(), 100, 100, {"Quartz": 1, "Calcite": 2, "Dolomite": 3}
    )
    assert mask[20, 20] == 1
    assert mask[50, 50] == 2
    assert mask[75, 75] == 3
    assert mask[5, 5] == 0


def test_convert_dataset_writes_unicode_paths(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    payload = {
        "imageWidth": 100,
        "imageHeight": 100,
        "shapes": shapes_fixture(),
    }
    (data_dir / "变3堇青石角岩1-2.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "空标签1-2.json").write_text(
        json.dumps(
            {
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [{"label": "Pore", "shape_type": "polygon", "points": [[0, 0], [10, 0], [10, 10]]}],
            }
        ),
        encoding="utf-8",
    )

    class_set = tmp_path / "classes.json"
    class_set.write_text(
        json.dumps({"version": "t", "labels": {"Quartz": "quartz", "Calcite": "calcite", "Dolomite": "dolomite"}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    models_dir = tmp_path / "models"

    report = convert_dataset(data_dir, out_dir, class_set, models_dir, previews=0)

    assert report["converted"] == 1
    assert report["skipped_zero_target"] == ["空标签1-2"]
    names = json.loads((models_dir / "class_names.json").read_text(encoding="utf-8"))
    assert names == ["background", "quartz", "calcite", "dolomite"]

    with (out_dir / "manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["slide_id"] == "变3堇青石角岩"
    assert rows[0]["classes"] == "calcite dolomite quartz"
    assert "\\" not in rows[0]["image"]
    assert "\\" not in rows[0]["mask"]

    mask_path = out_dir / "masks" / "变3堇青石角岩1-2.png"
    mask = imread_u(mask_path, cv2.IMREAD_UNCHANGED)
    assert mask is not None
    assert mask[50, 50] == 2
