import argparse
from pathlib import Path

import torch

from training.bn_fuse import fuse_conv_bn
from training.train_seg import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--out", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = build_model(args.arch, num_classes, pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    fuse_conv_bn(model)

    dummy = torch.randn(1, 3, args.size, args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    print(f"exported {args.out} with {num_classes} classes", flush=True)


if __name__ == "__main__":
    main()
