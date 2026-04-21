import argparse
import os

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

from datasets.dataset import PseudoLabelDataset
from test_files.metrics import TASK_INFO


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    rows = []
    for images, _ in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu()
        for prob in probs:
            rows.append(prob.numpy())
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate pseudo-labels for UWF4DR.")
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="resnet50")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--positive_threshold", type=float, default=0.95)
    parser.add_argument("--negative_threshold", type=float, default=0.01)
    args = parser.parse_args()

    info = TASK_INFO[args.task]
    df = pd.read_csv(args.csv_path)

    dataset = PseudoLabelDataset(df, image_column="image_path", root_dir=args.root_dir, use_preprocess=True, use_clahe=True)
    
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

    probs = predict_probs(model, loader, device)

    rows = []
    for (_, row), prob in zip(df.iterrows(), probs):
        if len(prob) != 2:
            pseudo_label = int(prob.argmax())
            confidence = float(prob.max())
            rows.append({"image": row["image_path"], "pseudo_label": pseudo_label, "probability": confidence})
            continue

        p1 = float(prob[1])
        if p1 >= args.positive_threshold:
            rows.append({"image": row["image_path"], "pseudo_label": 1, "probability": p1})
        elif p1 <= args.negative_threshold:
            rows.append({"image": row["image_path"], "pseudo_label": 0, "probability": p1})

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    print(f"[INFO] Saved {len(out_df)} pseudo-labels to {args.output_csv}")


if __name__ == "__main__":
    main()
