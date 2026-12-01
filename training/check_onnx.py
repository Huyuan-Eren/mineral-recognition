import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from training.train_seg import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--onnx", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--runs", default=20, type=int)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = build_model(args.arch, num_classes, pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for _ in range(args.runs):
        tensor = torch.randn(1, 3, args.size, args.size)
        with torch.no_grad():
            expected = model(tensor).numpy()
        actual = session.run(None, {"input": tensor.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(expected - actual).max()))
    print(f"max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, "ONNX 与 PyTorch 输出不一致，禁止发布"


if __name__ == "__main__":
    main()
