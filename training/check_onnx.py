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
    scale = max(1.0, float(np.abs(expected).max()))
    rel_diff = max_diff / scale
    mismatch = int((expected.argmax(axis=1) != actual.argmax(axis=1)).sum())
    pixels = expected.shape[2] * expected.shape[3]
    return max_diff, rel_diff, mismatch, pixels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--onnx", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--runs", default=20, type=int)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--max-diff", default=5e-3, type=float)
    parser.add_argument("--max-rel-diff", default=1e-3, type=float)
    parser.add_argument("--max-mismatch-ratio", default=1e-4, type=float)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = build_model(args.arch, num_classes, pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    fuse_conv_bn(model)

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    random_diff = 0.0
    random_rel = 0.0
    mismatch = 0
    total = 0
    for _ in range(args.runs):
        diff, rel, bad, pixels = _compare(
            model, session, torch.rand(1, 3, args.size, args.size)
        )
        random_diff = max(random_diff, diff)
        random_rel = max(random_rel, rel)
        mismatch += bad
        total += pixels
    random_ratio = mismatch / total if total else 0.0
    print(
        f"random: max_abs_diff={random_diff:.2e} max_rel_diff={random_rel:.2e} "
        f"argmax_mismatch={mismatch}/{total} ratio={random_ratio:.2e}",
        flush=True,
    )

    real_diff = 0.0
    real_rel = 0.0
    real_ratio = 0.0
    if args.manifest:
        images, masks = load_split(args.manifest)
        dataset = ThinSectionDataset(images, masks, args.size)
        real_mismatch = 0
        real_total = 0
        for index in range(len(dataset)):
            tensor, _ = dataset[index]
            diff, rel, bad, pixels = _compare(model, session, tensor.unsqueeze(0))
            real_diff = max(real_diff, diff)
            real_rel = max(real_rel, rel)
            real_mismatch += bad
            real_total += pixels
        real_ratio = real_mismatch / real_total if real_total else 0.0
        print(
            f"real: max_abs_diff={real_diff:.2e} max_rel_diff={real_rel:.2e} "
            f"argmax_mismatch={real_mismatch}/{real_total} "
            f"ratio={real_ratio:.2e}",
            flush=True,
        )

    ok = (
        random_diff < args.max_diff
        and random_rel < args.max_rel_diff
        and random_ratio < args.max_mismatch_ratio
        and real_ratio < args.max_mismatch_ratio
        and real_diff < args.max_diff
        and real_rel < args.max_rel_diff
    )
    assert ok, (
        "ONNX 与 PyTorch 差异超出阈值："
        f"max_abs_diff<{args.max_diff}, "
        f"max_rel_diff<{args.max_rel_diff}, "
        f"mismatch_ratio<{args.max_mismatch_ratio}"
    )


if __name__ == "__main__":
    main()
