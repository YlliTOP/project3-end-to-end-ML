from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

from data_loader import create_dataloaders
from sod_model import build_model
from utils import batch_metrics, ensure_dir, saliency_loss, save_json, seed_everything


def run_epoch(model, loader, optimizer, device, train: bool) -> dict[str, float]:
    model.train(train)
    totals = {"loss": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mae": 0.0}
    n_batches = 0

    progress = tqdm(loader, desc="train" if train else "valid", leave=False)
    for images, masks in progress:
        images = images.to(device)
        masks = masks.to(device)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = saliency_loss(logits, masks)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        metrics = batch_metrics(logits.detach(), masks)
        totals["loss"] += loss.item()
        for key, value in metrics.items():
            totals[key] += value
        n_batches += 1
        progress.set_postfix(loss=loss.item(), iou=metrics["iou"], f1=metrics["f1"])

    return {key: value / max(n_batches, 1) for key, value in totals.items()}


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_val_loss: float, history: list[dict]) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
        },
        path,
    )
    print(f"Checkpoint saved: {path}")


def load_checkpoint(path: Path, model, optimizer, device) -> tuple[int, float, list[dict]]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    print(f"Resumed from checkpoint: {path} at epoch {checkpoint['epoch']}")
    return checkpoint["epoch"] + 1, checkpoint["best_val_loss"], checkpoint.get("history", [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a from-scratch SOD model.")
    parser.add_argument("--data-root", type=str, default="data/raw")
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--variant", type=str, default="baseline", choices=["baseline", "improved"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--use-batchnorm", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = ensure_dir(Path("runs") / args.run_name)
    checkpoint_dir = ensure_dir(run_dir / "checkpoints")
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best_model.pt"

    train_loader, val_loader, _ = create_dataloaders(
        args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model = build_model(args.variant, image_size=args.image_size, dropout=args.dropout, use_batchnorm=args.use_batchnorm).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_loss = float("inf")
    history: list[dict] = []
    if args.resume and latest_path.exists():
        start_epoch, best_val_loss, history = load_checkpoint(latest_path, model, optimizer, device)

    epochs_without_improvement = 0
    for epoch in range(start_epoch, args.epochs + 1):
        should_stop = False
        print(f"\nEpoch {epoch}/{args.epochs} on {device}")
        train_stats = run_epoch(model, train_loader, optimizer, device, train=True)
        val_stats = run_epoch(model, val_loader, optimizer, device, train=False)

        row = {"epoch": epoch, "train": train_stats, "val": val_stats}
        history.append(row)
        print(
            f"train loss={train_stats['loss']:.4f}, val loss={val_stats['loss']:.4f}, "
            f"val IoU={val_stats['iou']:.4f}, val F1={val_stats['f1']:.4f}"
        )

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, optimizer, epoch, best_val_loss, history)
            print("Best model updated.")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation loss stopped improving.")
                should_stop = True

        save_json({"args": vars(args), "history": history}, run_dir / "history.json")
        save_checkpoint(latest_path, model, optimizer, epoch, best_val_loss, history)
        if should_stop:
            break


if __name__ == "__main__":
    main()
