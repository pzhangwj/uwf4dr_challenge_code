import argparse
import os

import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.dataset import UWF4DR_Dataset
from test_files.metrics import TASK_INFO
from test_files.test import test_complete


def main():
    parser = argparse.ArgumentParser(description="Evaluate a UWF4DR model.")
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="resnet50")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_path", type=str, default="eval_output")
    args = parser.parse_args()

    info = TASK_INFO[args.task]
    df = pd.read_csv(args.csv_path)
    dataset =  UWF4DR_Dataset(df, mode="test", task=args.task, root_dir=args.root_dir, use_preprocess=True, use_clahe=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.backbone, pretrained=False, num_classes=len(info["categories"]))
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    loss_fn = nn.CrossEntropyLoss()
    os.makedirs(args.save_path, exist_ok=True)
    test_complete(loader, model, loss_fn, phase="test", save_path=args.save_path, device=device)


if __name__ == "__main__":
    main()
