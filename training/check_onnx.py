import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from training.bn_fuse import fuse_conv_bn
from training.dataset import ThinSectionDataset
from training.train_seg import build_model, load_split


def _compare(model, session, tensor):
    with torch.no_grad():
        expected = model(tensor).numpy()
    actual = session.run(None, {"input": tensor.numpy()})[0]
    max_diff = float(np.abs(expected - actual).max())
    mismatch = int((expected.argmax(axis=1) != actual.argmax(axis=1)).sum())
    pixels = expected.shape[2] * expected.shape[3]
    return max_diff, mismatch, pixels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--onnx", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--runs", default=20, type=int)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--max-diff", default=1e-3, type=float)
    parser.add_argument("--max-mismatch-ratio", default=1e-4, type=float)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = build_model(args.arch, num_classes, pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    fuse_conv_bn(model)

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    max_diff = 0.0
    mismatch = 0
    total = 0
    for _ in range(args.runs):
        diff, bad, pixels = _compare(
            model, session, torch.randn(1, 3, args.size, args.size)
        )
        max_diff = max(max_diff, diff)
        mismatch += bad
        total += pixels
    random_ratio = mismatch / total if total else 0.0
    print(
        f"random: max_abs_diff={max_diff:.2e} "
        f"argmax_mismatch={mismatch}/{total} ratio={random_ratio:.2e}",
        flush=True,
    )

    real_ratio = 0.0
    if args.manifest:
        images, masks = load_split(args.manifest)
        dataset = ThinSectionDataset(images, masks, args.size)
        real_mismatch = 0
        real_total = 0
        for index in range(len(dataset)):
            tensor, _ = dataset[index]
            _, bad, pixels = _compare(model, session, tensor.unsqueeze(0))
            real_mismatch += bad
            real_total += pixels
        real_ratio = real_mismatch / real_total if real_total else 0.0
        print(
            f"real: argmax_mismatch={real_mismatch}/{real_total} "
            f"ratio={real_ratio:.2e}",
            flush=True,
        )

    ok = (
        max_diff < args.max_diff
        and random_ratio < args.max_mismatch_ratio
        and real_ratio < args.max_mismatch_ratio
    )
    assert ok, (
        "ONNX 与 PyTorch 差异超出阈值："
        f"max_abs_diff<{args.max_diff}, "
        f"mismatch_ratio<{args.max_mismatch_ratio}"
    )


if __name__ == "__main__":
    main()
