import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from datasets.dataset import UWF4DR_Dataset
from test_files.metrics import TASK_INFO
from test_files.test import test


def set_seed(random_seed=42):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train UWF4DR multi-task classifier.")
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="resnet50")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--test_fold", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="output")
    parser.add_argument("--use_gpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    print("Device:", device)

    info = TASK_INFO[args.task]
    df = pd.read_csv(args.csv_path)
    if "fold" not in df.columns:
        raise ValueError("Expected a 'fold' column in the CSV file.")

    df_train = df[~df["fold"].isin([args.val_fold, args.test_fold])].reset_index(drop=True)
    df_val = df[df["fold"] == args.val_fold].reset_index(drop=True)
    df_test = df[df["fold"] == args.test_fold].reset_index(drop=True)

    print("Train size:", len(df_train))
    print("Validation size:", len(df_val))
    print("Test size:", len(df_test))

    train_set = UWF4DR_Dataset(df_train, mode="train", task=args.task, root_dir=args.root_dir, use_preprocess=True, use_clahe=True)
    val_set = UWF4DR_Dataset(df_val, mode="val", task=args.task, root_dir=args.root_dir, use_preprocess=True, use_clahe=True)
    test_set = UWF4DR_Dataset(df_test, mode="test", task=args.task, root_dir=args.root_dir, use_preprocess=True, use_clahe=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    model = timm.create_model(args.backbone, pretrained=True, num_classes=len(info["categories"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    results_path = os.path.join(args.save_dir, info["task_name"], args.backbone.split(".")[0], f"fold_{args.val_fold}")
    os.makedirs(results_path, exist_ok=True)
    writer = SummaryWriter(log_dir=results_path)

    best_acc = 0.0
    best_auc = 0.0
    best_acc_path = os.path.join(results_path, "bestmodel_acc.pth")
    best_auc_path = os.path.join(results_path, "bestmodel_auc.pth")

    for epoch in range(args.epochs):
        model.train()
        running_corrects = 0
        running_loss = 0.0
        running_all = 0
        epoch_time = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            _, preds = torch.max(torch.softmax(logits, dim=1).data, dim=1)

            running_corrects += preds.eq(labels.view_as(preds)).sum().item()

            loss = criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
            running_all += images.size(0)

            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_acc = running_corrects / running_all
        epoch_loss = running_loss / running_all

        val_acc, val_loss, val_balanced_acc, val_auc, _, _, _ = test(val_loader, model, criterion, phase="val", device=device)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_acc_path)
            print(f"[INFO] Best ACC checkpoint saved at epoch {epoch} with val_acc={val_acc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), best_auc_path)
            print(f"[INFO] Best AUC checkpoint saved at epoch {epoch} with val_auc={val_auc:.4f}")

        writer.add_scalar("ACC/train", epoch_acc, epoch)
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("ACC/val", val_acc, epoch)
        writer.add_scalar("AUC/val", val_auc, epoch)
        writer.add_scalar("BalancedACC/val", val_balanced_acc, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)

        print(
            f"epoch: {epoch}, epoch acc: {epoch_acc:.4f}, epoch loss: {epoch_loss:.4f}, "
            f"val acc: {val_acc:.4f}, val auc: {val_auc:.4f}, val loss: {val_loss:.4f}, "
            f"time: {time.time() - epoch_time:.1f}s"
        )

    writer.close()

    checkpoint_to_load = best_auc_path if len(info["categories"]) == 2 else best_acc_path
    state_dict = torch.load(checkpoint_to_load, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    final_metrics = test(test_loader, model, criterion, phase="test", device=device)
    print("[INFO] Final test metrics:", final_metrics)


if __name__ == "__main__":
    main()
