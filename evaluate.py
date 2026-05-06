from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from data_loader import create_dataloaders
from sod_model import build_model
from utils import batch_metrics, ensure_dir, save_json, seed_everything


def load_model(checkpoint_path: str | Path, variant: str, image_size: int, device: torch.device):
    model = build_model(variant=variant, image_size=image_size).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


def save_visualization(image, mask, pred, out_path: Path) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()
    mask_np = mask.squeeze(0).cpu().numpy()
    pred_np = pred.squeeze(0).cpu().numpy()
    overlay = image_np.copy()
    overlay[..., 0] = 0.65 * overlay[..., 0] + 0.35 * pred_np

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    titles = ["Input", "Ground Truth", "Prediction", "Overlay"]
    arrays = [image_np, mask_np, pred_np, overlay]
    cmaps = [None, "gray", "gray", None]
    for ax, title, arr, cmap in zip(axes, titles, arrays, cmaps):
        ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SOD model.")
    parser.add_argument("--data-root", type=str, default="data/raw")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--run-name", type=str, default="evaluation")
    parser.add_argument("--variant", type=str, default="baseline", choices=["baseline", "improved"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(Path("runs") / args.run_name / "evaluation")
    _, _, test_loader = create_dataloaders(
        args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model = load_model(args.checkpoint, args.variant, args.image_size, device)

    totals = {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mae": 0.0}
    n_batches = 0
    inference_times: list[float] = []
    saved = 0

    for images, masks in tqdm(test_loader, desc="test"):
        images = images.to(device)
        masks = masks.to(device)
        start = time.perf_counter()
        logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_times.append((time.perf_counter() - start) / images.shape[0])

        metrics = batch_metrics(logits, masks)
        for key, value in metrics.items():
            totals[key] += value
        n_batches += 1

        probs = torch.sigmoid(logits).cpu()
        for i in range(images.shape[0]):
            if saved >= args.samples:
                break
            save_visualization(images[i].cpu(), masks[i].cpu(), probs[i], out_dir / f"sample_{saved:02d}.png")
            saved += 1

    results = {key: value / max(n_batches, 1) for key, value in totals.items()}
    results["avg_inference_ms"] = 1000.0 * sum(inference_times) / max(len(inference_times), 1)
    save_json(results, out_dir / "metrics.json")
    print(results)


if __name__ == "__main__":
    main()
