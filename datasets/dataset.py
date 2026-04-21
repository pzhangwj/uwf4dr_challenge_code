import os
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from test_files.metrics import TASK_INFO
from utils.transforms import train_augment, test_augment


def remove_black_border(image, threshold=10):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    coords = np.argwhere(mask)

    if coords.shape[0] == 0:
        return image

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    return image[y0:y1, x0:x1]


def center_square_crop(image):
    h, w, _ = image.shape
    size = min(h, w)
    start_x = (w - size) // 2
    start_y = (h - size) // 2
    return image[start_y:start_y + size, start_x:start_x + size]


def apply_clahe_rgb(image):
    # CLAHE on luminance channel in LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return image


def preprocess_uwf(image, final_size=(800, 800), apply_clahe=True):
    # 1. Remove black border
    image = remove_black_border(image)

    # 2. Square center crop
    image = center_square_crop(image)

    # 3. Resize to 1024 x 1024
    image = cv2.resize(image, (1024, 1024))

    # 4. Center crop to final size
    crop_h, crop_w = final_size
    start_y = (1024 - crop_h) // 2
    start_x = (1024 - crop_w) // 2
    image = image[start_y:start_y + crop_h, start_x:start_x + crop_w]

    # 5. CLAHE color normalization
    if apply_clahe:
        image = apply_clahe_rgb(image)

    return image


class UWF4DR_Dataset(Dataset):
    """Multi-task dataset for the UWF4DR challenge."""

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str = "train",
        task: int = 1,
        root_dir: str = "",
        image_size: Tuple[int, int] = (800, 800),
        use_preprocess: bool = True,
        use_clahe: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.mode = mode
        self.task = task
        self.root_dir = root_dir
        self.image_size = image_size
        self.use_preprocess = use_preprocess
        self.use_clahe = use_clahe

        if task not in TASK_INFO:
            raise ValueError(f"Unsupported task: {task}")

        self.label_column = TASK_INFO[task]["label_column"]
        self.categories = TASK_INFO[task]["categories"]
        self.targets = self.df[self.label_column].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def cal_cls_weight(self, weight_type: Optional[str] = "balanced") -> torch.Tensor:
        from sklearn.utils import class_weight

        class_weights = class_weight.compute_class_weight(
            class_weight=weight_type,
            classes=np.unique(self.targets),
            y=self.targets,
        )
        return torch.tensor(class_weights, dtype=torch.float32)

    def _resolve_path(self, image_name: str) -> str:
        if os.path.isabs(image_name):
            return image_name
        return os.path.join(self.root_dir, image_name)

    def _load_image(self, image_path: str):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.use_preprocess:
            image = preprocess_uwf(
                image,
                final_size=self.image_size,
                apply_clahe=self.use_clahe,
            )
        else:
            image = cv2.resize(image, (self.image_size[1], self.image_size[0]))

        return image

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = self._resolve_path(row["image"])
        label = int(self.targets[idx])

        image = self._load_image(image_path)
        image = train_augment(image) if self.mode == "train" else test_augment(image)

        return image, label


class PseudoLabelDataset(Dataset):
    """Dataset for pseudo-labeling on external datasets such as DeepDRiD."""

    def __init__(
        self,
        df,
        image_column="image_path",
        image_size=(800, 800),
        root_dir="",
        use_preprocess=True,
        use_clahe=True,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.image_column = image_column
        self.image_size = image_size
        self.root_dir = root_dir
        self.use_preprocess = use_preprocess
        self.use_clahe = use_clahe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row[self.image_column]

        if not os.path.isabs(image_path):
            image_path = os.path.join(self.root_dir, image_path)

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.use_preprocess:
            image = preprocess_uwf(
                image,
                final_size=self.image_size,
                apply_clahe=self.use_clahe,
            )
        else:
            image = cv2.resize(image, (self.image_size[1], self.image_size[0]))

        image = test_augment(image)

        return image, image_path