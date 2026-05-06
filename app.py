from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from sod_model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", type=str, default="runs/baseline/checkpoints/best_model.pt")
    parser.add_argument("--variant", type=str, default="baseline", choices=["baseline", "improved"])
    parser.add_argument("--image-size", type=int, default=128)
    args, _ = parser.parse_known_args()
    return args


@st.cache_resource
def load_model(checkpoint_path: str, variant: str, image_size: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(variant=variant, image_size=image_size).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model, device


def preprocess(image: Image.Image, image_size: int) -> torch.Tensor:
    image = image.convert("RGB")
    arr = np.array(image)
    arr = cv2.resize(arr, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = arr.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def make_overlay(image: Image.Image, pred: np.ndarray) -> Image.Image:
    original = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    pred_resized = cv2.resize(pred, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = np.zeros_like(original)
    heat[..., 0] = pred_resized
    overlay = np.clip(0.68 * original + 0.42 * heat, 0, 1)
    return Image.fromarray((overlay * 255).astype(np.uint8))


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="SOD Demo", layout="wide")
    st.title("Salient Object Detection Demo")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        st.error(f"Checkpoint not found: {checkpoint}")
        st.stop()

    model, device = load_model(str(checkpoint), args.variant, args.image_size)
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload an image to run inference.")
        return

    image = Image.open(uploaded)
    tensor = preprocess(image, args.image_size).to(device)
    start = time.perf_counter()
    with torch.no_grad():
        pred = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    mask_img = Image.fromarray((pred * 255).astype(np.uint8)).resize(image.size)
    overlay = make_overlay(image, pred)

    col1, col2, col3 = st.columns(3)
    col1.image(image, caption="Input", use_container_width=True)
    col2.image(mask_img, caption="Predicted Saliency Mask", use_container_width=True)
    col3.image(overlay, caption="Overlay", use_container_width=True)
    st.metric("Inference time", f"{elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
