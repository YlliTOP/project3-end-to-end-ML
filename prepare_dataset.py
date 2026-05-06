from __future__ import annotations

import argparse
from pathlib import Path

from data_loader import collect_samples
from utils import ensure_dir, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a SOD dataset and save a reproducible split manifest.")
    parser.add_argument("--data-root", type=str, default="data/raw")
    parser.add_argument("--output", type=str, default="data/splits/split_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    samples = collect_samples(args.data_root)
    shuffled = samples[:]

    import random

    random.shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    split_data = {
        "data_root": str(Path(args.data_root).resolve()),
        "seed": args.seed,
        "counts": {
            "total": n_total,
            "train": n_train,
            "val": n_val,
            "test": n_total - n_train - n_val,
        },
        "train": [{"image": str(s.image_path), "mask": str(s.mask_path)} for s in shuffled[:n_train]],
        "val": [{"image": str(s.image_path), "mask": str(s.mask_path)} for s in shuffled[n_train : n_train + n_val]],
        "test": [{"image": str(s.image_path), "mask": str(s.mask_path)} for s in shuffled[n_train + n_val :]],
    }

    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    save_json(split_data, output_path)
    print(f"Found {n_total} image/mask pairs.")
    print(f"Train: {n_train}, Val: {n_val}, Test: {n_total - n_train - n_val}")
    print(f"Split manifest saved to {output_path}")


if __name__ == "__main__":
    main()
