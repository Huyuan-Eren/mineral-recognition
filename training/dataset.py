import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A


def _imread(path, flags):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags)


def _build_train_transform(size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.5
            ),
            A.Resize(height=size, width=size),
        ]
    )


class ThinSectionDataset(Dataset):
    def __init__(self, image_paths, mask_paths, size: int = 512, train: bool = False):
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths 与 mask_paths 数量不一致")
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.size = size
        self.transform = _build_train_transform(size) if train else None

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = _imread(self.image_paths[index], cv2.IMREAD_COLOR)
        mask = _imread(self.mask_paths[index], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"无法读取 {self.image_paths[index]}")

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            augmented = self.transform(image=rgb, mask=mask)
            rgb = augmented["image"]
            mask = augmented["mask"]
        else:
            rgb = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(
                mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST
            )

        rgb = rgb.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()
        mask_tensor = torch.from_numpy(np.asarray(mask).astype(np.int64))
        return image_tensor, mask_tensor
