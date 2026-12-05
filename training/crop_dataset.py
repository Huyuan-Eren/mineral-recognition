import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A

from training.dataset import _imread


def _build_crop_transform() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.5
            ),
        ]
    )


class CropDataset(Dataset):
    """Native-resolution random crops; avoids resizing 2560x1920 down to 512."""

    def __init__(
        self,
        image_paths,
        mask_paths,
        size: int = 512,
        crops_per_image: int = 4,
        foreground_prob: float = 0.0,
        train: bool = True,
        center: bool = False,
        source_size: int | None = None,
    ):
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths 与 mask_paths 数量不一致")
        if crops_per_image < 1:
            raise ValueError("crops_per_image 必须 >= 1")
        if source_size is not None and source_size < size:
            raise ValueError("source_size 不能小于 size")
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.size = size
        self.source_size = source_size or size
        self.crops_per_image = 1 if center else crops_per_image
        self.foreground_prob = 0.0 if center else foreground_prob
        self.center = center
        self.transform = _build_crop_transform() if train and not center else None
        self._foreground: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.image_paths) * self.crops_per_image

    def _foreground_coords(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if index not in self._foreground:
            mask = _imread(self.mask_paths[index], cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"无法读取 {self.mask_paths[index]}")
            ys, xs = np.nonzero(mask)
            self._foreground[index] = (ys, xs)
        return self._foreground[index]

    def __getitem__(self, index: int):
        image_index = index // self.crops_per_image
        image = _imread(self.image_paths[image_index], cv2.IMREAD_COLOR)
        mask = _imread(self.mask_paths[image_index], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"无法读取 {self.image_paths[image_index]}")

        height, width = image.shape[:2]
        source = self.source_size
        size = self.size
        pad_bottom = max(0, source - height)
        pad_right = max(0, source - width)
        if pad_bottom or pad_right:
            image = cv2.copyMakeBorder(
                image, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101
            )
            mask = cv2.copyMakeBorder(
                mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0
            )
        height, width = image.shape[:2]
        max_y = max(0, height - source)
        max_x = max(0, width - source)

        if self.center:
            top = max_y // 2
            left = max_x // 2
        elif np.random.random() < self.foreground_prob:
            ys, xs = self._foreground_coords(image_index)
            if len(ys):
                pick = np.random.randint(len(ys))
                top = int(np.clip(ys[pick] - source // 2, 0, max_y))
                left = int(np.clip(xs[pick] - source // 2, 0, max_x))
            else:
                top = int(np.random.randint(max_y + 1))
                left = int(np.random.randint(max_x + 1))
        else:
            top = int(np.random.randint(max_y + 1))
            left = int(np.random.randint(max_x + 1))

        crop_image = image[top : top + source, left : left + source]
        crop_mask = mask[top : top + source, left : left + source]
        if source != size:
            crop_image = cv2.resize(
                crop_image, (size, size), interpolation=cv2.INTER_AREA
            )
            crop_mask = cv2.resize(
                crop_mask, (size, size), interpolation=cv2.INTER_NEAREST
            )
        rgb = cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            augmented = self.transform(image=rgb, mask=crop_mask)
            rgb = augmented["image"]
            crop_mask = augmented["mask"]

        rgb = rgb.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()
        mask_tensor = torch.from_numpy(np.asarray(crop_mask).astype(np.int64))
        return image_tensor, mask_tensor
